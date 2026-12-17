# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Fake upstream objects for the pretrained encoders.

The fakes replace what each encoder loads from ``transformers``,
``chronos``, ``timesfm3`` and ``tirex`` (a tokenizer and a network, a
network of images, a Chronos pipeline, TimesFM's and TiRex's
networks) and the checkpoint download, so
that an encoder's own code (its ``_load``, its pooling, its padding, its
reading of items) runs on a CPU in milliseconds with nothing downloaded.
Each fake pads a batch as upstream does, and gives a padded position a
state of 1e6, so that pooling that reads padding shows. They need torch
and the packages of the ``encoders`` extra.
"""

import importlib
import importlib.util
import json
import pathlib
import re
import types

import numpy as np
import pytest

import fakes
import lazy
from lazy.encoders import _pretrained

LAZY_SEAMS = (
    "lazy.models._hub.Checkpoint.download",
    "lazy.models._hub.Checkpoint.download_files",
)
"""The private lazy names that :func:`install` patches."""

PAD = 1e6
"""The state of a padded or missing position, which pooling must skip."""


class Tokens(dict):
    """A batch of token ids and their mask, as a tokenizer returns it."""

    def to(self, device):
        """The batch itself; it lives on the CPU."""
        return self


class Tokenizer:
    """One token per word between a first and a last, padded on a side.

    A word's id is its number of characters, and its offsets are where it
    is in the text; the first and the last tokens, 101 and 102, span no
    character, and truncation keeps them, as upstream's does. Without
    truncation, it gives only the ids of a list of texts.
    """

    padding_side = "right"
    pad_token_id = 0

    def __call__(
        self,
        text,
        padding=False,
        truncation=False,
        max_length=None,
        return_tensors=None,
        return_offsets_mapping=False,
        return_special_tokens_mask=False,
        verbose=True,
        return_attention_mask=True,
        return_token_type_ids=True,
    ):
        import torch  # noqa: PLC0415 - collected without torch installed.

        # Truncated to a length, or counted whole, as the encoder asks.
        assert truncation == (max_length is not None)
        if not truncation:
            assert not (padding or return_tensors or verbose)
            assert not (return_attention_mask or return_token_type_ids)
            return {"input_ids": [_tokens(t, None)[0] for t in text]}
        if isinstance(text, str):
            assert not padding and return_tensors is None
            codes, offsets = _tokens(text, max_length)
            tokens = {"input_ids": codes, "attention_mask": [1] * len(codes)}
            if return_offsets_mapping:
                tokens["offset_mapping"] = offsets
            if return_special_tokens_mask:
                tokens["special_tokens_mask"] = [1, *[0] * (len(codes) - 2), 1]
            return tokens
        assert (padding, return_tensors) == (True, "pt")
        codes = [_tokens(t, max_length)[0] for t in text]
        width = max(map(len, codes))
        ids = torch.zeros((len(text), width), dtype=torch.long)
        mask = torch.zeros((len(text), width), dtype=torch.long)
        for row, code in enumerate(codes):
            held = (
                slice(len(code))
                if self.padding_side == "right"
                else slice(width - len(code), width)
            )
            ids[row, held] = torch.tensor(code)
            mask[row, held] = 1
        return Tokens(input_ids=ids, attention_mask=mask)


def _tokens(text, max_length):
    """The ids of a text's tokens, and their offsets, as a list each."""
    words = [match.span() for match in re.finditer(r"\S+", text)]
    words = words if max_length is None else words[: max_length - 2]
    codes = [101, *(end - start for start, end in words), 102]
    return codes, [(0, 0), *words, (0, 0)]


class Network:
    """What a network shares: its device, ``to`` and ``eval``."""

    def __init__(self, width):
        import torch  # noqa: PLC0415

        self.width = width
        self.device = torch.device("cpu")

    def to(self, device):
        """The network itself, on the CPU."""
        return self

    def eval(self):
        """The network itself."""
        return self


class TextModel(Network):
    """States that mix each token with its text; padding is 1e6.

    A token's input embedding is a row of cosines of its id, and its state
    is the hyperbolic tangent of that embedding plus the mean embedding of
    the tokens of its text, which the mask names: as upstream's attention
    does, a padded position changes no other.
    """

    def __init__(self, width):
        import torch  # noqa: PLC0415

        super().__init__(width)
        waves = torch.arange(1, width + 1, dtype=torch.float32)
        table = torch.cos(torch.arange(1024)[:, None] * waves)
        self.embeddings = torch.nn.Embedding.from_pretrained(table)

    def get_input_embeddings(self):
        """The lookup of the tokens' input embeddings."""
        return self.embeddings

    def __call__(self, input_ids=None, attention_mask=None, inputs_embeds=None):
        import torch  # noqa: PLC0415

        assert (input_ids is None) != (inputs_embeds is None)
        if inputs_embeds is None:
            inputs_embeds = self.embeddings(input_ids)
        assert inputs_embeds.dtype == torch.float32
        held = attention_mask[..., None] == 1
        weights = held.to(inputs_embeds.dtype)
        mean = (inputs_embeds * weights).sum(dim=1, keepdim=True)
        mean = mean / weights.sum(dim=1, keepdim=True)
        states = torch.where(held, torch.tanh(inputs_embeds + mean), PAD)
        return types.SimpleNamespace(last_hidden_state=states)


class ImageModel(Network):
    """An embedding that is a fixed function of weighted channel means.

    It reads the pixels that lazy prepares, shape (n, 3, height, width),
    and weighs each by a ramp down the rows and across the columns, so
    that a turned image gives another embedding. It records the shape and
    the settings of each pass in ``calls`` and whether hidden states were
    requested in ``hidden_states_requested``.
    """

    def __init__(
        self,
        width,
        mid_width=None,
        *,
        network_kind="AutoModel",
        patch=None,
    ):
        super().__init__(width)
        self.mid_width = mid_width
        self.network_kind = network_kind
        self.patch = patch
        self.calls = []
        self.hidden_states_requested = []
        if network_kind == "CLIPVisionModelWithProjection":
            self.hidden_width = width + 256
            self.vision_model = types.SimpleNamespace(
                post_layernorm=lambda state: state * 0.9 - 0.1
            )
            self.visual_projection = lambda state: state[:, :width] * 1.1
        elif network_kind == "SiglipVisionModel":
            self.post_layernorm = lambda state: state * 1.2 + 0.05
            self.head = lambda state: state.mean(dim=1)
        elif mid_width is None:
            self.layernorm = lambda state: state * 1.3 + 0.2

    def _hidden_states(self, token, height, width):
        """Returns architecture-matching hidden states for ``token``."""
        import torch  # noqa: PLC0415

        step = self.patch or 16
        grid_h, grid_w = max(1, height // step), max(1, width // step)
        if self.mid_width is not None:
            ramp = torch.linspace(0.7, 1.8, grid_w, dtype=torch.float32)
            ramp = ramp.reshape(1, 1, 1, grid_w)
            mid_map = (
                token[:, : self.mid_width, None, None].float() * ramp
            ).expand(-1, -1, grid_h, grid_w)
            last_w = max(1, grid_w // 2)
            last_ramp = torch.linspace(0.7, 1.8, last_w, dtype=torch.float32)
            last_ramp = last_ramp.reshape(1, 1, 1, last_w)
            last_map = (token[:, :, None, None].float() * last_ramp).expand(
                -1, -1, max(1, grid_h // 2), last_w
            )
            return (
                mid_map[:, : self.mid_width // 4],
                mid_map[:, : self.mid_width // 2],
                mid_map,
                last_map,
            )
        token_f = token.float()
        if self.network_kind == "SiglipVisionModel":
            patches = (
                token_f[:, None, :].expand(-1, grid_h * grid_w, -1).clone()
            )
            if grid_h * grid_w > 1:
                patches[:, 0] = 0.0
            base = patches
        else:
            state_width = getattr(self, "hidden_width", self.width)
            seq = torch.zeros(
                (len(token), 1 + grid_h * grid_w, state_width),
                dtype=torch.float32,
                device=token.device,
            )
            seq[:, 0, : self.width] = token_f
            base = seq
        return tuple(base * (0.6 + 0.1 * idx) for idx in range(5))

    def __call__(self, pixel_values, **settings):
        import torch  # noqa: PLC0415

        assert pixel_values.dtype == torch.float32
        assert set(settings) <= {
            "interpolate_pos_encoding",
            "output_hidden_states",
        }
        recorded = {
            key: value
            for key, value in settings.items()
            if key != "output_hidden_states"
        }
        self.calls.append((tuple(pixel_values.shape), recorded))
        self.hidden_states_requested.append(
            bool(settings.get("output_hidden_states"))
        )
        height, width = pixel_values.shape[2:]
        ramp = (
            torch.linspace(1, 2, height)[:, None]
            + 2 * torch.linspace(1, 2, width)[None, :]
        )
        means = (pixel_values.double() * ramp).mean(dim=(2, 3))
        waves = torch.arange(1, self.width // 3 + 2, dtype=torch.float64)
        token = torch.sin(means[:, :, None] * waves)
        token = token.reshape(len(means), -1)[:, : self.width]
        result = types.SimpleNamespace(pooler_output=token, image_embeds=token)
        if settings.get("output_hidden_states"):
            result.hidden_states = self._hidden_states(token, height, width)
        return result


class Chronos:
    """Chronos's ``embed``: left padding, tokens of ``patch`` values.

    A token's state is the mean of its observed values times a ramp, and
    the summary token's is the mean of the series; a padded or wholly
    missing token's is 1e6. Its ``model`` encodes the same way.
    """

    def __init__(self, width, patch):
        self.width = width
        self.patch = patch
        self.model = ChronosModel(self)

    def embed(self, context):
        import torch  # noqa: PLC0415

        tokens = [-(-len(values) // self.patch) for values in context]
        states = torch.full((len(context), max(tokens) + 1, self.width), PAD)
        ramp = torch.linspace(0, 1, self.width)
        for row, values in enumerate(context):
            pad = torch.full((tokens[row] * self.patch - len(values),), np.nan)
            grid = torch.cat([pad, values]).reshape(-1, self.patch)
            means = grid.nanmean(dim=1)
            own = torch.cat([means, values.nanmean()[None]])
            own = torch.where(own.isnan(), PAD, own)
            states[row, -len(own) :] = own[:, None] * ramp
        return states, None


class Chronos2(Chronos):
    """Chronos-2's ``embed``: a masked output token after the summary.

    The output token's state is 1e6, and each series' states come as a
    tensor of one variate.
    """

    def embed(self, inputs):
        import torch  # noqa: PLC0415

        states, _ = super().embed(inputs)
        output = torch.full((len(inputs), 1, self.width), PAD)
        return list(torch.cat([states, output], dim=1)[:, None]), None


class ChronosModel:
    """The ``encode`` of a Chronos-Bolt or Chronos-2 pipeline's model.

    It reads float32 series padded on the left with ``NaN``, and gives
    the states of its pipeline's ``embed``: as a tensor for Chronos-Bolt,
    and in an output of the encoder for Chronos-2.
    """

    def __init__(self, pipeline):
        import torch  # noqa: PLC0415

        self.pipeline = pipeline
        self.device = torch.device("cpu")

    def encode(self, context):
        import torch  # noqa: PLC0415

        assert context.dtype == torch.float32
        # A series starts at its first finite value; the rest is padding.
        series = [row[int(row.isfinite().int().argmax()) :] for row in context]
        states, _ = Chronos.embed(self.pipeline, series)
        if not isinstance(self.pipeline, Chronos2):
            return states, None
        output = torch.full((len(series), 1, self.pipeline.width), PAD)
        states = torch.cat([states, output], dim=1)
        return types.SimpleNamespace(last_hidden_state=states), None


class TimesFM(Network):
    """TimesFM's decoder: tokens of ``patch`` values, its padding masked.

    A token's state is the mean of its values that are not padding times a
    ramp to 1, plus the frequency indicator, which TimesFM 2.0 alone reads;
    a token of padding alone gets 1e6.
    """

    def __init__(self, width, patch, freq):
        super().__init__(width)
        self.patch = patch
        self.freq = freq

    def __call__(self, past_values, past_values_padding, freq=None):
        import torch  # noqa: PLC0415

        assert (freq is None) == (self.freq is None)
        if freq is not None:
            assert freq.shape == (len(past_values), 1)
            assert freq.dtype == torch.long

        tokens = (len(past_values), -1, self.patch)
        values = past_values.double().reshape(tokens)
        real = (past_values_padding == 0).reshape(tokens)
        means = (values * real).sum(dim=2) / real.sum(dim=2).clamp(min=1)
        ramp = torch.linspace(0, 1, self.width, dtype=torch.float64)
        states = means[..., None] * ramp
        if freq is not None:
            states = states + freq[..., None]
        states[~real.any(dim=2)] = PAD
        return types.SimpleNamespace(last_hidden_state=states)


class TimesFM3(Network):
    """TimesFM 3's ``decode``: patches of ``patch`` values from the first.

    A patch's state is the mean of its values that are not masked times a
    ramp to 1, and a masked patch's is 1e6. TimesFM 3's states depend on
    the patch a series starts at, so a series must start at the first.
    """

    def __init__(self, width, patch):
        super().__init__(width)
        self.patch = patch

    def to(self, device, dtype):
        """The network itself, which must be in float32."""
        import torch  # noqa: PLC0415

        assert dtype == torch.float32
        return self

    def parameters(self):
        """One tensor, on the CPU."""
        import torch  # noqa: PLC0415

        return iter([torch.zeros(1)])

    def decode(self, target, horizon, mask, return_aux_outputs):
        import torch  # noqa: PLC0415

        assert (horizon, return_aux_outputs) == (1, True)
        assert target.shape[1] == 1
        assert mask.dtype == torch.bool
        tokens = (len(target), -1, self.patch)
        values = target[:, 0].double().reshape(tokens)
        real = (~mask).reshape(tokens)
        assert real[:, 0].any(), "a series does not start at the first patch"
        means = (values * real).sum(dim=2) / real.sum(dim=2).clamp(min=1)
        ramp = torch.linspace(0, 1, self.width, dtype=torch.float64)
        states = means[..., None] * ramp
        states[~real.any(dim=2)] = PAD
        # The horizon's two patches, after the context's.
        future = torch.full((len(target), 2, self.width), PAD)
        states = torch.cat([states, future], dim=1)[:, None]
        return None, {"__call__:transformer_output": states}


class TiRex(Network):
    """TiRex's ``_forward_model``: every layer's state of each patch.

    It keeps upstream's tokenizer. A patch's state in layer ``l`` is a ramp
    to 1 plus ``l + 1`` times the mean of its observed values, as the
    tokenizer scaled them; a patch with none gets 1e6.
    """

    def __init__(self, width, patch, layers):
        import tirex  # noqa: PLC0415

        super().__init__(width)
        self.layers = layers
        self.tokenizer = tirex.models.patcher.PatchedTokenizer(patch)
        self.config = types.SimpleNamespace(nan_mask_value=0)

    def to(self, dtype):
        """The network itself, which must be in float64 on a CPU."""
        import torch  # noqa: PLC0415

        assert dtype == torch.float64
        return self

    def parameters(self):
        """One tensor in float64, on the CPU."""
        import torch  # noqa: PLC0415

        return iter([torch.zeros(1, dtype=torch.float64)])

    def _forward_model(
        self,
        input,  # noqa: A002 - upstream's name.
        return_all_hidden=False,
    ):
        import torch  # noqa: PLC0415

        assert return_all_hidden
        values, observed = input.chunk(2, dim=2)
        count = observed.sum(dim=2)
        means = (values * observed).sum(dim=2) / count.clamp(min=1)
        ramp = torch.linspace(0, 1, self.width // self.layers).to(values)
        layer = torch.arange(1, self.layers + 1).to(values)
        states = ramp + means[..., None, None] * layer[:, None]
        states[count == 0] = PAD
        return None, states


def install(monkeypatch, tmp_path):
    """Installs the fakes; returns how often each model's network loads.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        tmp_path: A directory to stand in for the downloaded weights.

    Returns:
        A dict that counts loads by ``"<modality>:<model>"``.
    """
    transformers = pytest.importorskip("transformers")
    chronos = pytest.importorskip("chronos")
    loads = {}

    def download(checkpoint, local_files_only=False):
        path = tmp_path / checkpoint.backend / checkpoint.version
        if checkpoint.backend == "spectrum":
            _write_spectrum_config(path, checkpoint.version)
        return path

    def recipe(path):
        """The recipe of the network whose weights are at ``path``."""
        path = pathlib.Path(path)
        key = f"{path.parent.name}:{path.name}"
        loads[key] = loads.get(key, 0) + 1
        return lazy.encoders.get_encoder(path.parent.name).recipes[path.name]

    def network(path, **settings):
        # Every setting that changes an embedding is pinned, never left to
        # the installed transformers' defaults.
        assert settings == _pretrained.PINNED
        found = recipe(path)
        modality = pathlib.Path(path).parent.name
        if modality == "time":
            return TimesFM(found.states, found.patch, found.freq)
        if modality == "image":
            return ImageModel(
                found.width,
                mid_width=found.mid_width,
                network_kind=found.network,
                patch=found.patch,
            )
        return TextModel(found.width)

    def pipeline(path, device_map, **settings):
        import torch  # noqa: PLC0415

        found = recipe(path)
        float32 = {"torch_dtype": torch.float32}
        assert settings == (_pretrained.PINNED if found.pinned else float32)
        cls = Chronos2 if found.outputs else Chronos
        return cls(found.states, found.patch)

    def timesfm3_network(path):
        found = recipe(path)
        return TimesFM3(found.states, found.patch)

    def tirex_network(path, backend, device):
        # The torch backend: the CUDA kernels run in bfloat16.
        assert backend == "torch"
        path = pathlib.Path(path)
        assert path.name == "model.ckpt"
        found = recipe(path.parent)
        return TiRex(found.states, found.patch, layers=12)

    def safetensors_state(file_path, device="cpu"):
        import torch  # noqa: PLC0415

        path = pathlib.Path(file_path).parent
        recipe(path)
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if path.name == "moment-1-small":
            from lazy import _spectrum_moment  # noqa: PLC0415

            net = _spectrum_moment.moment_from_config(config)
            state = _seeded_state(torch, net, 0)
            state.pop("encoder.embed_tokens.weight", None)
            state["head.linear.weight"] = torch.zeros(1)
            state["head.linear.bias"] = torch.zeros(1)
            return state
        from lazy import _spectrum_mantis  # noqa: PLC0415

        net = _spectrum_mantis.mantis_backbone_cls()(config)
        return _seeded_state(torch, net, 1)

    fakes.patch(
        monkeypatch,
        LAZY_SEAMS,
        {
            "lazy.models._hub.Checkpoint.download": download,
            "lazy.models._hub.Checkpoint.download_files": (
                lambda checkpoint, names: download(checkpoint)
            ),
        },
    )
    for owner in (
        transformers.AutoModel,
        transformers.SiglipVisionModel,
        transformers.CLIPVisionModelWithProjection,
    ):
        monkeypatch.setattr(owner, "from_pretrained", network)
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda path: Tokenizer(),
    )
    monkeypatch.setattr(
        chronos.BaseChronosPipeline, "from_pretrained", pipeline
    )
    if installed("safetensors"):
        safetensors_torch = importlib.import_module("safetensors.torch")
        monkeypatch.setattr(safetensors_torch, "load_file", safetensors_state)
    # The packages of TimesFM 3 and TiRex come only with their own extras
    # or installs, so their fakes stand in only where they are installed.
    if installed("timesfm3"):
        timesfm3 = importlib.import_module("timesfm3.torch")
        monkeypatch.setattr(
            timesfm3.TimesFM3Torch, "from_pretrained", timesfm3_network
        )
    if installed("tirex"):
        tirex = importlib.import_module("tirex")
        monkeypatch.setattr(tirex.TiRexZero, "from_pretrained", tirex_network)
    return loads


def installed(module):
    """Whether ``module`` can be imported, without importing it."""
    return importlib.util.find_spec(module) is not None


def _write_spectrum_config(path, model):
    """Writes a minimal fast backbone config for ``model`` in ``path``."""
    path.mkdir(parents=True, exist_ok=True)
    if model == "moment-1-small":
        config = {
            "seq_len": 512,
            "patch_len": 8,
            "patch_stride_len": 8,
            "t5_config": {
                "architectures": ["T5Model"],
                "d_model": 512,
                "d_ff": 32,
                "d_kv": 64,
                "num_heads": 4,
                "num_layers": 1,
                "num_decoder_layers": 0,
                "vocab_size": 1,
                "is_encoder_decoder": False,
                "feed_forward_proj": "gated-gelu",
            },
        }
    else:
        config = {
            "hidden_dim": 256,
            "num_patches": 32,
            "seq_len": 512,
            "scalar_scales": [1e-2, 1.0, 1e2],
            "hidden_dim_scalar_enc": 8,
            "epsilon_scalar_enc": 1.1,
            "kernel_size": 5,
            "transf_depth": 1,
            "transf_num_heads": 4,
            "transf_mlp_dim": 32,
            "transf_dim_head": 64,
            "transf_dropout": 0.0,
        }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"")


def _seeded_state(torch, network, seed):
    """Builds a deterministic small state dict matching ``network``."""
    generator = torch.Generator().manual_seed(seed)
    param_names = set(dict(network.named_parameters()))
    state = {}
    for name, tensor in network.state_dict().items():
        if name not in param_names:
            state[name] = tensor.clone()
        elif "norm" in name and tensor.ndim == 1 and name.endswith("weight"):
            state[name] = torch.ones_like(tensor)
        elif name.endswith(".scale") and tensor.ndim == 1:
            state[name] = torch.ones_like(tensor)
        elif tensor.ndim == 1 and name.endswith("bias"):
            state[name] = torch.zeros_like(tensor)
        else:
            state[name] = (
                torch.randn(
                    tensor.shape, generator=generator, dtype=tensor.dtype
                )
                * 0.02
            )
    return state
