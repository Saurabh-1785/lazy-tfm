"""Tests of lazy.encoders.Network, an encoder from a user's torch module."""

import functools

import numpy as np
import pytest
from sklearn import base as sklearn_base

import lazy
from lazy import _steps
from lazy.encoders import _network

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
        ({}, [np.full((4, 4), np.nan)], ValueError, "finite values"),
    ],
)
def test_what_a_network_cannot_read_is_refused(options, items, error, message):
    options = {"module": _cnn(bands=1), "device": "cpu", **options}
    with pytest.raises(error, match=message):
        lazy.encoders.Network(**options).fit(items)


def test_a_clone_shares_the_module_which_fit_copies():
    encoder = lazy.encoders.Network(_cnn(), device="cpu", batch_size=2)
    clone = sklearn_base.clone(encoder.fit(_cutouts()))
    assert clone.get_params()["batch_size"] == 2
    assert clone.module is encoder.module
    assert not hasattr(clone, "module_")
    np.testing.assert_allclose(
        clone.fit_transform(_cutouts()), encoder.fit_transform(_cutouts())
    )
