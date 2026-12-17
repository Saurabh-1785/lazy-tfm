"""Tests of lazy.encoders.Network, an encoder from a user's torch module."""

import collections
import dataclasses
import functools
import json

import fakes as backend_fakes
import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
import standins

import lazy
from lazy import _steps
from lazy.encoders import _network
from lazy.models import registry

torch = pytest.importorskip("torch")


def _cnn(bands=5, width=4, seed=0):
    """A small convolutional network: (n, bands, h, w) -> (n, width)."""
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Conv2d(bands, 3, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(3, width),
    )


def _cutouts(n=4, shape=(8, 8, 5), seed=1):
    return list(np.random.default_rng(seed).normal(size=(n, *shape)))


def _by_hand(module, images):
    """The module on each image, channels first, in float32."""
    with torch.no_grad():
        stack = torch.tensor(np.stack(images), dtype=torch.float32)
        return module.eval()(stack.permute(0, 3, 1, 2)).double().numpy()


def test_a_conv_network_round_trips_through_fit_transform_and_the_cache(
    tmp_path, monkeypatch
):
    module, images = _cnn(), _cutouts()
    encoder = lazy.encoders.Network(module, device="cpu", cache=tmp_path)
    embeddings = encoder.fit(images).transform([*images, None])
    assert embeddings.shape == (5, 4)
    np.testing.assert_allclose(
        embeddings[:4], _by_hand(module, images), rtol=1e-6
    )
    assert np.isnan(embeddings[4]).all()
    assert list(encoder.get_feature_names_out()) == [
        f"image_network_{i}" for i in range(4)
    ]

    # A second encoder of the same weights reads the cache, and runs nothing.
    def fail(self, items):
        raise AssertionError("encoded again")

    monkeypatch.setattr(_network.Network, "_encode", fail)
    again = lazy.encoders.Network(_cnn(), device="cpu", cache=tmp_path)
    np.testing.assert_array_equal(
        again.fit(images).transform(images), embeddings[:4]
    )


def test_fit_leaves_the_callers_module_as_it_was():
    module = _cnn().train()
    lazy.encoders.Network(module, device="cpu").fit(_cutouts())
    assert module.training
    assert all(parameter.requires_grad for parameter in module.parameters())


def test_fit_copies_a_module_with_staticmethod_and_classmethod_attributes():
    @dataclasses.dataclass(slots=True)
    class _SlottedHelper:
        fn: staticmethod

    class _WithDescriptors(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = _cnn()
            self.helper = staticmethod(lambda x: x)
            self.cls_helper = classmethod(lambda cls, x: x)
            self.ordered = collections.OrderedDict(
                [("nested", staticmethod(lambda x: x))]
            )
            self.slotted = _SlottedHelper(staticmethod(lambda x: x))
            self.frozen = frozenset([classmethod(lambda cls, x: x)])

        def forward(self, images):
            return self.net(self.helper.__func__(images))

    module = _WithDescriptors().train()
    images = _cutouts()
    encoder = lazy.encoders.Network(module, device="cpu").fit(images)
    embeddings = encoder.transform(images)
    assert embeddings.shape == (len(images), 4)
    np.testing.assert_allclose(
        embeddings, _by_hand(module.net, images), rtol=1e-6
    )
    assert module.training
    assert all(parameter.requires_grad for parameter in module.parameters())


def test_other_weights_or_functions_change_the_cache_key():
    images = _cutouts()

    def identity(**options):
        encoder = lazy.encoders.Network(device="cpu", **options)
        return encoder.fit(images)._cache_identity()

    base = identity(module=_cnn())
    assert identity(module=_cnn()) == base
    assert identity(module=_cnn(seed=1)) != base
    assert identity(module=_cnn(), output=torch.tanh) != base


def test_a_cache_refuses_a_function_its_name_may_not_identify(tmp_path):
    encoder = lazy.encoders.Network(
        _cnn(), output=lambda out: out, device="cpu", cache=tmp_path
    )
    with pytest.raises(TypeError, match="pass cache=False"):
        encoder.fit(_cutouts()).transform(_cutouts())


def test_a_cache_refuses_a_callable_object_named_by_its_class(tmp_path):
    encoder = lazy.encoders.Network(
        _cnn(),
        output=functools.partial(torch.flatten, start_dim=1),
        device="cpu",
        cache=tmp_path,
    )
    with pytest.raises(TypeError, match="may not identify"):
        encoder.fit(_cutouts()).transform(_cutouts())


def test_a_clone_keeps_set_outputs_setting():
    encoder = lazy.encoders.Network(_cnn(), device="cpu")
    encoder.set_output(transform="pandas")
    table = sklearn_base.clone(encoder).fit_transform(_cutouts())
    assert list(table.columns)[:1] == ["image_network_0"]


def test_a_networks_group_label_names_its_modules_class():
    model = lazy.encoders.Network(_cnn(), output=_by_hand, device="cpu")
    assert lazy.interp._label(model) == (
        "image: Network(module=Sequential, output=_by_hand)"
    )


def test_networks_of_other_modules_are_other_encoders():
    one, other = _cnn(), _cnn(seed=1)
    structure = lazy._granularity.structure
    network = lazy.encoders.Network
    assert structure(network(one)) == structure(network(one))
    assert structure(network(one)) != structure(network(other))
    assert structure(network(one)) != structure(network(one, output=abs))


@pytest.mark.parametrize(
    ("shapes", "bands"), [([(6, 6), (6, 6), (5, 7)], 1), ([(6, 6, 3)], 3)]
)
def test_images_of_any_bands_and_shapes_read_channels_first(shapes, bands):
    generator = np.random.default_rng(2)
    images = [generator.normal(size=shape) for shape in shapes]
    module = _cnn(bands=bands)
    embeddings = lazy.encoders.Network(module, device="cpu").fit_transform(
        images
    )
    for image, row in zip(images, embeddings, strict=True):
        bands_last = image if image.ndim == 3 else image[..., None]
        np.testing.assert_allclose(
            row, _by_hand(module, [bands_last])[0], rtol=1e-6
        )


def test_a_forward_gives_what_transform_gives_and_reaches_the_pixels():
    images = _cutouts()
    encoder = lazy.encoders.Network(_cnn(), device="cpu", batch_size=3)
    stacked = torch.tensor(
        encoder.fit(images)._stacked(images), requires_grad=True
    )
    forward = encoder.forward(stacked)
    forward.sum().backward()
    np.testing.assert_allclose(
        forward.detach().numpy(), encoder.transform(images), rtol=1e-6
    )
    assert forward.dtype == torch.float64
    assert stacked.grad.abs().sum() > 0
    assert _steps.gradient_kind(encoder) == "differentiable"


def test_a_preprocess_outside_torch_makes_a_barrier():
    def through_numpy(images):
        array = images.detach().cpu().numpy().transpose(0, 3, 1, 2)
        return torch.from_numpy(array.copy())

    encoder = lazy.encoders.Network(
        _cnn(), preprocess=through_numpy, device="cpu"
    ).fit(_cutouts())
    assert _steps.gradient_kind(encoder) == "barrier"
    with pytest.raises(_steps.BarrierError, match="write them in torch"):
        encoder.forward(torch.zeros((1, 8, 8, 5), dtype=torch.float64))
    # It still encodes.
    np.testing.assert_allclose(
        encoder.transform(_cutouts()),
        _by_hand(encoder.module, _cutouts()),
        rtol=1e-6,
    )


def test_a_series_network_reads_series_as_they_are():
    module = torch.nn.Linear(10, 2).double()
    series = list(np.random.default_rng(3).normal(size=(3, 10)))
    encoder = lazy.encoders.Network(module, modality="time", device="cpu")
    with torch.no_grad():
        expected = module(torch.tensor(np.stack(series))).numpy()
    np.testing.assert_allclose(encoder.fit_transform(series), expected)
    assert encoder.precision is np.float64


def test_a_text_network_takes_its_preprocess_and_is_a_barrier():
    module = torch.nn.EmbeddingBag(128, 3)

    def codes(texts):
        width = max(map(len, texts))
        return torch.tensor(
            [[ord(c) % 128 for c in text.ljust(width)] for text in texts]
        )

    texts = ["a lazy model", "of tables"]
    encoder = lazy.encoders.Network(
        module, modality="text", preprocess=codes, device="cpu"
    )
    with torch.no_grad():
        expected = module(codes(texts[:1])).numpy()
    embeddings = encoder.fit_transform(texts)
    np.testing.assert_allclose(embeddings[0], expected[0], rtol=1e-6)
    assert _steps.gradient_kind(encoder) == "barrier"


def test_a_module_whose_output_is_a_tuple_takes_output():
    class Pair(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = _cnn(bands=1)

        def forward(self, images):
            return self.cnn(images), images

    images = list(np.random.default_rng(4).normal(size=(2, 6, 6)))
    with pytest.raises(ValueError, match="pass output= to pick it"):
        lazy.encoders.Network(Pair(), device="cpu").fit(images)
    encoder = lazy.encoders.Network(
        Pair(), output=lambda out: out[0], device="cpu"
    )
    assert encoder.fit_transform(images).shape == (2, 4)


@pytest.mark.parametrize(
    ("options", "items", "error", "message"),
    [
        ({"module": None}, [np.ones((4, 4))], TypeError, "torch.nn.Module"),
        ({"modality": "audio"}, [np.ones((4, 4))], ValueError, "modality"),
        ({"modality": "text"}, ["a"], ValueError, "needs preprocess"),
        ({"output": 3}, [np.ones((4, 4))], TypeError, "callable"),
        ({}, [None, None], ValueError, "every item that fit got"),
        ({}, [np.ones(4)], ValueError, r"2 or 3 axes"),
        ({}, [np.where(np.eye(4), np.nan, 1.0)], ValueError, "finite values"),
        # An image with no finite value is missing, as None is.
        ({}, [np.full((4, 4), np.nan)], ValueError, "every item that fit got"),
    ],
)
def test_what_a_network_cannot_read_is_refused(options, items, error, message):
    options = {"module": _cnn(bands=1), "device": "cpu", **options}
    with pytest.raises(error, match=message):
        lazy.encoders.Network(**options).fit(items)


class _Float64Identity(torch.nn.Module):
    """The series itself, in float64, which its buffer sets."""

    def __init__(self):
        super().__init__()
        self.register_buffer("one", torch.ones((), dtype=torch.float64))

    def forward(self, series):
        return series * self.one


def _gappy():
    """Series of one length with gaps inside, at both ends and inf."""
    series = np.random.default_rng(5).normal(size=(3, 12)).cumsum(axis=1)
    series[0, [3, 4, 5, 9]] = np.nan
    series[1, [0, 1, 11]] = np.nan
    series[1, 6] = np.inf
    series[2, 7] = -np.inf
    return list(series)


def _unobserved():
    """A series of two channels, the second with no finite value."""
    return np.stack([np.arange(5.0), np.full(5, np.nan)], axis=1)


def _interp(series):
    """Each channel of a series with its gaps filled by numpy.interp."""
    columns = series.reshape(len(series), -1)
    t = np.arange(len(series))
    filled = [
        np.interp(t, t[np.isfinite(c)], c[np.isfinite(c)]) for c in columns.T
    ]
    return np.stack(filled, axis=1).reshape(series.shape)


def test_a_series_gap_is_filled_as_numpy_interp_fills_it():
    gappy = _gappy()
    # A series of two channels, each with gaps of its own.
    two = np.stack([gappy[0], gappy[1]], axis=1)
    for items in (gappy, [two, two[::-1]]):
        encoder = lazy.encoders.Network(
            _Float64Identity(), modality="time", device="cpu"
        )
        rows = encoder.fit_transform(items)
        expected = np.stack([_interp(item).ravel() for item in items])
        np.testing.assert_allclose(rows, expected, rtol=1e-14, atol=1e-14)
        # The finite values are kept as they are.
        finite = np.isfinite(np.stack([item.ravel() for item in items]))
        np.testing.assert_array_equal(rows[finite], expected[finite])


def test_the_gradient_of_a_filled_value_goes_to_its_finite_neighbours():
    gappy = _gappy()
    module = torch.nn.Linear(12, 3).double()
    encoder = lazy.encoders.Network(module, modality="time", device="cpu")
    encoder.fit(gappy)
    stacked = encoder._stacked(gappy)
    gaps = ~np.isfinite(np.stack(gappy))
    # The gaps are NaN in the gradient's input, infinite values included.
    np.testing.assert_array_equal(np.isnan(stacked), gaps)
    tensor = torch.tensor(stacked, requires_grad=True)
    forward = encoder.forward(tensor)
    np.testing.assert_allclose(
        forward.detach().numpy(), encoder.transform(gappy), rtol=1e-13
    )
    weights = torch.tensor([0.3, -1.2, 2.0], dtype=torch.float64)
    (forward * weights).sum().backward()
    gradient = tensor.grad.numpy()
    assert np.isfinite(gradient).all()
    assert (gradient[gaps] == 0).all()

    # Central differences in the finite values, through transform.
    def objective(series):
        return encoder.transform(series) @ weights.numpy()

    step = 1e-4
    for row, column in zip(*np.nonzero(~gaps), strict=True):
        up, down = np.stack(gappy), np.stack(gappy)
        up[row, column] += step
        down[row, column] -= step
        difference = (objective(up)[row] - objective(down)[row]) / (2 * step)
        np.testing.assert_allclose(
            gradient[row, column], difference, rtol=1e-8, atol=1e-10
        )


def test_a_trainer_gets_the_series_with_its_gaps_filled():
    seen = []

    def record(network, items, y, random_state):
        seen.extend(items)

    gappy = _gappy()
    lazy.encoders.Network(
        _Float64Identity(), modality="time", device="cpu", train=record
    ).fit(gappy, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(
        np.stack(seen), np.stack([_interp(item) for item in gappy]), rtol=1e-14
    )


def test_supervised_training_reads_series_with_gaps():
    gappy = _gappy() * 4
    y = np.random.default_rng(6).normal(size=len(gappy))
    encoder = lazy.encoders.Network(
        torch.nn.Linear(12, 2).double(),
        modality="time",
        device="cpu",
        train=lazy.encoders.Supervised(epochs=2),
        random_state=0,
    )
    assert np.isfinite(encoder.fit_transform(gappy, y)).all()


@pytest.mark.parametrize(
    ("options", "items", "message"),
    [
        ({"missing": "refuse"}, _gappy(), "missing='refuse' reads finite"),
        ({"missing": "drop"}, _gappy(), "missing must be one of"),
        # A series with a channel of no finite value is missing, so fit
        # finds no item to set the width; under "refuse", it is refused.
        ({}, [_unobserved()], "with a channel of no finite value"),
        ({"missing": "refuse"}, [_unobserved()], "missing='refuse' reads"),
    ],
)
def test_a_series_network_refuses_gaps_it_cannot_or_may_not_fill(
    options, items, message
):
    encoder = lazy.encoders.Network(
        _Float64Identity(), modality="time", device="cpu", **options
    )
    with pytest.raises(ValueError, match=message):
        encoder.fit(items)


def test_a_series_with_an_unobserved_channel_is_missing_with_a_warning():
    observed = [np.stack([np.arange(5.0), -np.arange(5.0)], axis=1)] * 2
    items = [_unobserved(), observed[0], _unobserved(), observed[1]]
    seen = []

    def record(network, items, y, random_state):
        del network, y, random_state  # Unused: it records the items.
        seen.extend(items)

    encoder = lazy.encoders.Network(
        _Float64Identity(), modality="time", device="cpu", train=record
    )
    with pytest.warns(lazy.LazyWarning) as caught:
        rows = encoder.fit(items, [0.0, 1.0, 2.0, 3.0]).transform(items)
    assert len(caught) == 1
    assert "to 2 of 4 series" in str(caught[0].message)
    assert "missing='refuse'" in str(caught[0].message)
    assert encoder.width_ == 10  # From the first observed series.
    assert len(seen) == 2  # The trainer gets the observed ones alone.
    assert np.isnan(rows[[0, 2]]).all()
    np.testing.assert_array_equal(rows[[1, 3]], encoder.transform(observed))


def test_a_series_with_an_unobserved_channel_is_refused_by_the_fill():
    """forward, called directly, cannot gather from a channel of no value."""
    with pytest.raises(ValueError, match="a channel of a series has none"):
        _network._interpolated(torch.from_numpy(_unobserved()[None]))
    encoder = lazy.encoders.Network(
        _Float64Identity(), modality="time", device="cpu"
    ).fit([np.ones((5, 2))])
    with pytest.raises(ValueError, match="a channel of a series has none"):
        encoder.forward(torch.from_numpy(_unobserved()[None]))


def test_a_pickle_from_before_missing_reads_its_series_as_before():
    series = [np.arange(12.0), np.arange(12.0) ** 2]
    encoder = lazy.encoders.Network(
        _Float64Identity(), modality="time", device="cpu"
    ).fit(series)
    state = encoder.__getstate__()
    del state["missing"]  # It did not exist before.
    old = lazy.encoders.Network.__new__(lazy.encoders.Network)
    old.__setstate__(state)
    assert old.missing == "interpolate"
    np.testing.assert_array_equal(
        old.transform(series), encoder.transform(series)
    )


def test_missing_enters_the_cache_key_but_at_interpolate():
    """A cache filed before ``missing`` existed stays valid by default."""
    series = [np.arange(12.0)]

    def identity(**options):
        encoder = lazy.encoders.Network(
            _Float64Identity(), modality="time", device="cpu", **options
        )
        return json.loads(encoder.fit(series)._cache_identity())

    default = identity()
    assert "missing" not in default[-1]
    assert identity(missing="refuse")[-1] == {
        **default[-1],
        "missing": "refuse",
    }


def test_integrated_gradients_give_a_series_gap_nothing_and_add_up(
    monkeypatch,
):
    generator = np.random.default_rng(8)
    curves = generator.normal(size=(30, 16)).cumsum(axis=1)
    curves[::3, 4] = np.nan
    curves[1::3, [0, 15]] = np.nan
    X = pd.DataFrame({"curve": list(curves)})
    y = np.nanmean(curves, axis=1)
    backend = backend_fakes.install("tabpfn", monkeypatch)(
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    )
    encoder = lazy.encoders.Network(
        torch.nn.Linear(16, 3).double(), modality="time", device="cpu"
    )
    tab = lazy.Tabularizer({"curve": encoder}, n_columns=3, remainder="drop")
    model = lazy.make_pipeline(tab, backend).fit(X[:24], y[:24])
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
    assert values.shape == (1, 6, 16)
    assert (values[:, np.isnan(curves[24:])] == 0).all()
    assert np.isfinite(values).all()
    # Completeness: a right Riemann sum of 128 steps is within 5% of the
    # largest gain.
    gained = explanation.full_values - explanation.base_values
    np.testing.assert_allclose(
        explanation.values.sum(axis=-1),
        gained,
        atol=0.05 * np.abs(gained).max(),
    )


def test_a_clone_shares_the_module_which_fit_copies():
    encoder = lazy.encoders.Network(_cnn(), device="cpu", batch_size=2)
    clone = sklearn_base.clone(encoder.fit(_cutouts()))
    assert clone.get_params()["batch_size"] == 2
    assert clone.module is encoder.module
    assert not hasattr(clone, "module_")
    np.testing.assert_allclose(
        clone.fit_transform(_cutouts()), encoder.fit_transform(_cutouts())
    )


# -- learning in fit ----------------------------------------------------------


def _recorder():
    """A trainer that records what it gets and trains nothing; its record."""
    seen = {}

    def record(network, items, y, random_state):
        embeddings = network(torch.from_numpy(np.stack(items[:2])))
        seen.update(
            n=len(items),
            shapes={np.shape(item) for item in items},
            y=np.array(y),
            random_state=random_state,
            training=network.training,
            width=network.width,
            grad=embeddings.requires_grad,
        )

    return record, seen


def _shifted(network, items, y, random_state):
    """A trainer that adds 1 to the last layer's bias."""
    with torch.no_grad():
        network.module[-1].bias.add_(1.0)


def test_train_gets_the_items_that_have_a_target_on_a_trainable_network():
    record, seen = _recorder()
    module, images = _cnn(), _cutouts(n=5)
    encoder = lazy.encoders.Network(
        module, device="cpu", train=record, random_state=7
    )
    y = [0.5, np.nan, 1.5, 2.5, 3.5]
    encoder.fit([*images[:4], None], y)
    # The missing item and the item without a target are left out.
    assert seen["n"] == 3
    assert seen["shapes"] == {(8, 8, 5)}
    np.testing.assert_array_equal(seen["y"], [0.5, 1.5, 2.5])
    assert seen["random_state"] == 7
    assert seen["training"] and seen["grad"] and seen["width"] == 4
    # After training, the copy is frozen and in evaluation mode.
    assert not encoder.module_.training
    assert not any(p.requires_grad for p in encoder.module_.parameters())
    assert all(p.requires_grad for p in module.parameters())


def test_what_train_does_to_the_weights_is_in_the_embeddings_and_forward():
    module, images = _cnn(), _cutouts()
    plain = lazy.encoders.Network(module, device="cpu").fit(images)
    trained = lazy.encoders.Network(module, device="cpu", train=_shifted)
    trained.fit(images, np.arange(4.0))
    np.testing.assert_allclose(
        trained.transform(images), plain.transform(images) + 1.0, rtol=1e-6
    )
    pixels = torch.tensor(np.stack(images), requires_grad=True)
    trained.forward(pixels).sum().backward()
    assert pixels.grad is not None and pixels.grad.abs().sum() > 0


def test_targets_that_do_not_fit_the_items_are_refused():
    encoder = lazy.encoders.Network(_cnn(), device="cpu", train=_shifted)
    with pytest.raises(ValueError, match="3 targets for 4 items"):
        encoder.fit(_cutouts(), [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="two items at least"):
        encoder.fit(_cutouts(), [1.0, np.nan, np.nan, np.nan])


@pytest.mark.parametrize("bad_targets", [True, False])
def test_a_failed_refit_preserves_the_fitted_network(tmp_path, bad_targets):
    """Keep fitted weights, cache identity, and width after either failure."""
    fail = False

    def train(network, items, y, random_state):
        _shifted(network, items, y, random_state)
        if fail:
            with torch.no_grad():
                network.module[-1].bias.zero_()
            raise RuntimeError("trainer failed")

    images = _cutouts()
    encoder = lazy.encoders.Network(
        _cnn(), device="cpu", train=train, cache=tmp_path
    ).fit(images, np.arange(4.0))
    expected = encoder.transform(images)
    module, digest, width = encoder.module_, encoder.digest_, encoder.width_
    fail = not bad_targets
    if bad_targets:
        with pytest.raises(ValueError, match="3 targets for 4 items"):
            encoder.fit(images, np.arange(3.0))
    else:
        with pytest.raises(RuntimeError, match="trainer failed"):
            encoder.fit(images, np.arange(4.0))
    assert encoder.module_ is module
    assert encoder.digest_ == digest
    assert encoder.width_ == width
    np.testing.assert_array_equal(encoder.transform(images), expected)


def test_without_targets_train_gets_none_and_supervised_refuses():
    record, seen = _recorder()
    images = _cutouts(n=3)
    lazy.encoders.Network(_cnn(), device="cpu", train=record).fit(
        [*images, None]
    )
    assert seen["n"] == 3 and seen["y"].item() is None
    supervised = lazy.encoders.Network(
        _cnn(), device="cpu", train=lazy.encoders.Supervised()
    )
    with pytest.raises(ValueError, match="Supervised needs the targets"):
        supervised.fit(images)


def test_a_part_of_the_module_that_the_caller_froze_is_not_trained():
    images, y = _bright(24, seed=0)
    module = _cnn(bands=2)
    module[0].requires_grad_(False)
    before = [value.clone() for value in module.parameters()]
    trainer = lazy.encoders.Supervised(n_bins=4, epochs=3, batch_size=8)
    encoder = lazy.encoders.Network(module, device="cpu", train=trainer)
    trained = list(encoder.fit(images, y).module_.parameters())
    # The frozen convolution keeps its weights; the last layer changes.
    torch.testing.assert_close(trained[0], before[0])
    torch.testing.assert_close(trained[1], before[1])
    assert not torch.equal(trained[-1], before[-1])


def test_a_tabularizer_passes_the_targets_and_its_seed_to_a_network():
    pd = pytest.importorskip("pandas")
    record, seen = _recorder()
    images = _cutouts(n=6)
    table = pd.DataFrame({"cutout": images})
    y = np.arange(6.0)
    encoder = lazy.encoders.Network(_cnn(), device="cpu", train=record)
    tab = lazy.Tabularizer({"cutout": encoder}, n_columns=None, random_state=3)
    tab.fit_transform(table, y)
    np.testing.assert_array_equal(seen["y"], y)
    seeded = seen.pop("random_state")
    assert isinstance(seeded, int)
    # One seed of the Tabularizer gives the encoder one seed.
    sklearn_base.clone(tab).fit_transform(table, y)
    assert seen["random_state"] == seeded


def _bright(n, seed):
    """Images whose target is the brightness of their first band."""
    rng = np.random.default_rng(seed)
    images = rng.normal(size=(n, 8, 8, 2))
    y = rng.uniform(-2.0, 2.0, n)
    images[..., 0] += y[:, None, None]
    return list(images), y


def _linear_fit(features, y):
    """The R² of least squares from the features to ``y``."""
    design = np.column_stack([features, np.ones(len(y))])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ coef
    return 1.0 - residual.var() / y.var()


def test_supervised_training_puts_the_target_into_the_embedding():
    images, y = _bright(160, seed=0)
    tests, y_test = _bright(120, seed=1)
    # A network that discards the first band cannot see the target.
    module = _cnn(bands=2, width=4, seed=2)
    with torch.no_grad():
        module[0].weight[:, 0] = 0.0
    before = lazy.encoders.Network(module, device="cpu").fit(images)
    trainer = lazy.encoders.Supervised(n_bins=8, epochs=20, batch_size=32)
    after = lazy.encoders.Network(
        module, device="cpu", train=trainer, random_state=0
    ).fit(images, y)
    assert _linear_fit(before.transform(tests), y_test) < 0.2
    assert _linear_fit(after.transform(tests), y_test) > 0.8


def test_supervised_training_is_repeated_by_its_seed():
    images, y = _bright(60, seed=0)
    trainer = lazy.encoders.Supervised(n_bins=4, epochs=5, batch_size=16)

    def fitted(seed):
        encoder = lazy.encoders.Network(
            _cnn(bands=2), device="cpu", train=trainer, random_state=seed
        )
        return encoder.fit(images, y).transform(images)

    np.testing.assert_array_equal(fitted(0), fitted(0))
    assert not np.array_equal(fitted(0), fitted(1))


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("n_bins", 1),
        ("epochs", 0),
        ("batch_size", 2.5),
        ("patience", "3"),
        ("learning_rate", 0.0),
        ("learning_rate", float("inf")),
        ("weight_decay", -1.0),
        ("validation_fraction", 1.0),
    ],
)
def test_supervised_refuses_a_setting_it_cannot_use(name, value):
    with pytest.raises((TypeError, ValueError), match=name):
        lazy.encoders.Supervised(**{name: value})


def test_a_trained_network_is_cached_by_its_trained_weights(tmp_path):
    images, y = _bright(20, seed=0)
    trainer = lazy.encoders.Supervised(n_bins=4, epochs=3, batch_size=8)
    trained = lazy.encoders.Network(
        _cnn(bands=2), device="cpu", cache=tmp_path, train=trainer
    ).fit(images, y)
    plain = lazy.encoders.Network(
        _cnn(bands=2), device="cpu", cache=tmp_path
    ).fit(images)
    assert trained._cache_identity() != plain._cache_identity()
    assert not np.allclose(trained.transform(images), plain.transform(images))


def test_network_train_handles_class_targets_and_skips_missing():
    images = _cutouts(n=6)
    seen = {}

    def record(network, items, y, random_state):
        seen["y"] = y
        seen["random_state"] = random_state

    net = lazy.encoders.Network(_cnn(), device="cpu", train=record)

    y_cat = pd.Categorical(["a", "b", None, "a", "b", "c"], ordered=True)
    net.fit(images, y_cat)
    assert isinstance(seen["y"], pd.Categorical)
    assert list(seen["y"]) == ["a", "b", "a", "b", "c"]
    assert seen["y"].ordered is True

    y_bool = np.array([True, False, True, False, True, False])
    net.fit(images, y_bool)
    assert seen["y"].dtype == np.bool_

    with pytest.raises(ValueError, match="got 4 targets for 6 items"):
        net.fit(images, np.array(["a", "b", "c", "a"]))
    with pytest.raises(ValueError, match="two items at least"):
        net.fit(images, pd.Categorical(["a", None, None, None, None, None]))


def _bright_classes(n, seed):
    rng = np.random.default_rng(seed)
    images = rng.normal(size=(n, 8, 8, 2))
    shift = rng.choice([-2.5, 0.0, 2.5], size=n)
    images[..., 0] += shift[:, None, None]
    labels = np.where(shift > 1.0, "hi", np.where(shift < -1.0, "lo", "mid"))
    return list(images), labels


def test_supervised_training_on_class_targets_and_imbalanced_holdout():
    images, y_cls = _bright_classes(150, seed=0)
    tests, y_test = _bright_classes(90, seed=1)
    y_test_codes = np.searchsorted(["hi", "lo", "mid"], y_test).astype(float)
    module = _cnn(bands=2, width=4, seed=2)
    with torch.no_grad():
        module[0].weight[:, 0] = 0.0
    before = lazy.encoders.Network(module, device="cpu").fit(images)
    trainer = lazy.encoders.Supervised(epochs=20, batch_size=32)
    after = lazy.encoders.Network(
        module, device="cpu", train=trainer, random_state=0
    ).fit(images, y_cls)
    assert _linear_fit(before.transform(tests), y_test_codes) < 0.2
    assert _linear_fit(after.transform(tests), y_test_codes) > 0.7

    after_again = lazy.encoders.Network(
        module, device="cpu", train=trainer, random_state=0
    ).fit(images, y_cls)
    np.testing.assert_array_equal(
        after.transform(tests), after_again.transform(tests)
    )

    # Singleton class in imbalanced labels stays out of validation safely.
    y_singleton = y_cls[:25].copy()
    y_singleton[y_singleton == "lo"] = "mid"
    y_singleton[0] = "lo"
    singleton_net = lazy.encoders.Network(
        _cnn(bands=2, width=4, seed=3),
        device="cpu",
        train=lazy.encoders.Supervised(epochs=2, batch_size=8),
        random_state=0,
    ).fit(images[:25], y_singleton)
    assert np.isfinite(singleton_net.transform(images[:5])).all()


def test_supervised_tabularizer_pipeline_with_integer_lazy_classifier(
    monkeypatch,
):
    monkeypatch.setitem(registry.ESTIMATORS, "tabpfn", standins.SoftKNNStandIn)
    images, y_str = _bright_classes(60, seed=4)
    y_int = np.searchsorted(["hi", "lo", "mid"], y_str)
    table = pd.DataFrame({"cutout": images})
    encoder = lazy.encoders.Network(
        _cnn(bands=2, width=4, seed=1),
        device="cpu",
        train=lazy.encoders.Supervised(epochs=6, batch_size=16),
    )
    piped = lazy.make_pipeline(
        lazy.Tabularizer({"cutout": encoder}, n_columns=None, random_state=0),
        lazy.LazyClassifier("tabpfn", n_estimators=2, progress=False),
    ).fit(table, y_int)
    np.testing.assert_array_equal(piped[-1].classes_, [0, 1, 2])
    probs = piped.predict_proba(table.iloc[:8])
    assert probs.shape == (8, 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)


def test_network_supports_spectrum_modality_and_missing_interpolation():
    spectra = [
        np.array([1.0, np.nan, 3.0, 5.0]),
        np.array([2.0, 4.0, np.inf, 8.0]),
    ]
    module = torch.nn.Linear(4, 2).double()
    enc = lazy.encoders.Network(module, modality="spectrum", device="cpu").fit(
        spectra
    )
    transformed = enc.transform(spectra)
    expected = module(
        torch.tensor(
            [[1.0, 2.0, 3.0, 5.0], [2.0, 4.0, 6.0, 8.0]], dtype=torch.float64
        )
    )
    np.testing.assert_allclose(transformed, expected.detach().numpy())
    tensor = torch.tensor(enc._stacked(spectra), requires_grad=True)
    forward = enc.forward(tensor)
    forward.sum().backward()
    np.testing.assert_allclose(forward.detach().numpy(), transformed)
    assert tensor.grad.isfinite().all()
    assert (tensor.grad[torch.isnan(tensor)] == 0).all()

    refused = lazy.encoders.Network(
        module, modality="spectrum", missing="refuse", device="cpu"
    )
    with pytest.raises(ValueError, match="missing='refuse'"):
        refused.fit_transform(spectra[:1])
