# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Differentiable MOMENT spectral backbone loaded from pinned safetensors.

Lazy imports isolate ``torch``, ``safetensors``, and ``transformers`` so
:mod:`lazy` and test collection succeed without optional packages installed.
The encoder loads ``AutonLab/MOMENT-1-small`` weights into a ``transformers``
``T5EncoderModel`` without requiring the ``momentfm`` package.
"""

from __future__ import annotations

import functools
import json
import math
import pathlib
from typing import Any

from lazy import _arrays

__all__ = ["load_moment", "moment_backbone_cls", "moment_from_config"]


@functools.cache
def _torch() -> tuple[Any, Any, Any]:
    """Lazily imports ``torch``, ``torch.nn``, and ``torch.nn.functional``."""
    import torch  # noqa: PLC0415 - optional, heavy extra.
    from torch import nn  # noqa: PLC0415 - optional, heavy extra.
    from torch.nn import functional  # noqa: PLC0415 - optional, heavy extra.

    return torch, nn, functional


def _revin_normalize(values: Any, eps: float, mask: Any = None) -> Any:
    """Overflow-safe differentiable reversible instance normalization."""
    torch, _, _ = _torch()
    if mask is None:
        mean = values.mean(dim=-1, keepdim=True)
        centred = values - mean
        scale = (
            centred.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
        )
        variance = (centred / scale).square().mean(dim=-1, keepdim=True)
        stdev = scale * _arrays.deviation(variance, 0.0) + eps
        return centred / stdev
    observed = mask.unsqueeze(1).expand_as(values).bool()
    count = observed.sum(dim=-1, keepdim=True).clamp(min=1)
    mean = torch.where(observed, values, 0.0).sum(dim=-1, keepdim=True) / count
    centred = torch.where(observed, values - mean, 0.0)
    scale = centred.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    variance = (centred / scale).square().sum(dim=-1, keepdim=True) / count
    stdev = scale * _arrays.deviation(variance, 0.0) + eps
    return torch.where(observed, centred / stdev, 0.0)


@functools.cache
def _moment_revin_cls() -> type[Any]:
    """Builds differentiable masked RevIN module class for MOMENT."""
    import torch  # noqa: PLC0415 - optional, heavy extra.

    class _MomentRevIN(torch.nn.Module):
        """Masked reversible instance normalization preserving gradients."""

        def __init__(self, eps: float = 1e-5) -> None:
            super().__init__()
            self.eps = eps

        def forward(self, values: Any, mask: Any = None) -> Any:
            """Normalizes each channel with full gradient flow."""
            return _revin_normalize(values, self.eps, mask=mask)

    return _MomentRevIN


@functools.cache
def _moment_pos_cls() -> type[Any]:
    """Builds fixed sinusoidal positional embedding class for MOMENT."""
    import torch  # noqa: PLC0415 - optional, heavy extra.

    class _MomentPosEmbed(torch.nn.Module):
        """Fixed sinusoidal positional embedding for MOMENT patches."""

        def __init__(self, d_model: int, max_len: int = 5000) -> None:
            super().__init__()
            encoding = torch.zeros(max_len, d_model, dtype=torch.float32)
            position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(
                1
            )
            scale = (
                torch.arange(0, d_model, 2, dtype=torch.float32)
                * -(math.log(10000.0) / d_model)
            ).exp()
            encoding[:, 0::2] = torch.sin(position * scale)
            encoding[:, 1::2] = torch.cos(position * scale)
            self.register_buffer("pe", encoding.unsqueeze(0))

        def forward(self, embedded: Any) -> Any:
            """Returns positional encodings sliced to the patch count."""
            return self.pe[:, : embedded.size(2)]

    return _MomentPosEmbed


@functools.cache
def _moment_patch_cls() -> type[Any]:
    """Builds linear patch projection and mask token embedding for MOMENT."""
    import torch  # noqa: PLC0415 - optional, heavy extra.

    nn = torch.nn
    pos_cls = _moment_pos_cls()

    class _MomentPatchEmbed(torch.nn.Module):
        """Linear patch projection and mask token embedding."""

        def __init__(self, d_model: int = 512, patch_len: int = 8) -> None:
            super().__init__()
            self.patch_len = patch_len
            self.d_model = d_model
            self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
            self.mask_embedding = nn.Parameter(torch.zeros(d_model))
            self.position_embedding = pos_cls(d_model)

        def forward(self, patches: Any, mask: Any = None) -> Any:
            """Projects unfolded patches and adds positional embeddings."""
            embedded = self.value_embedding(patches)
            if mask is not None:
                patch_mask = mask.unfold(
                    dimension=-1, size=self.patch_len, step=self.patch_len
                )
                valid = (patch_mask.sum(dim=-1) == self.patch_len).to(
                    patches.dtype
                )
                expanded = valid[:, None, :, None].expand_as(embedded)
                embedded = (
                    expanded * embedded + (1.0 - expanded) * self.mask_embedding
                )
            return embedded + self.position_embedding(embedded)

    return _MomentPatchEmbed


@functools.cache
def moment_backbone_cls() -> type[Any]:
    """Builds the differentiable T5-backed MOMENT patch encoder class."""
    import torch  # noqa: PLC0415 - optional, heavy extra.
    import transformers  # noqa: PLC0415 - optional, heavy extra.

    functional = torch.nn.functional
    revin_cls = _moment_revin_cls()
    patch_cls = _moment_patch_cls()

    class _MomentBackbone(torch.nn.Module):
        """Differentiable T5-backed MOMENT patch encoder."""

        def __init__(
            self,
            t5_config: Any,
            *,
            seq_len: int,
            patch_len: int,
            stride: int,
        ) -> None:
            super().__init__()
            self.seq_len = seq_len
            self.patch_len = patch_len
            self.stride = stride
            self.d_model = int(t5_config.d_model)
            self.revin = revin_cls()
            self.patch_embedding = patch_cls(self.d_model, self.patch_len)
            self.encoder = transformers.T5EncoderModel(t5_config).get_encoder()

        def tokens(self, spectra: Any) -> Any:
            """Encodes spectra into states of shape (n, patches, d_model)."""
            resized = functional.interpolate(
                spectra.unsqueeze(1),
                size=self.seq_len,
                mode="linear",
                align_corners=False,
            )
            normed = self.revin(resized)
            patches = normed.unfold(
                dimension=-1, size=self.patch_len, step=self.stride
            )
            enc_in = self.patch_embedding(patches)
            n_patches = enc_in.shape[2]
            outputs = self.encoder(
                inputs_embeds=enc_in.reshape(
                    resized.shape[0], n_patches, self.d_model
                ),
                attention_mask=None,
            )
            return outputs.last_hidden_state

    return _MomentBackbone


def moment_from_config(config: dict[str, Any]) -> Any:
    """Instantiates an uninitialized MOMENT backbone from parsed JSON."""
    import transformers  # noqa: PLC0415 - optional, heavy extra.

    t5_params = dict(config["t5_config"], attn_implementation="sdpa")
    t5_config = transformers.T5Config.from_dict(t5_params)
    patch_len = int(config.get("patch_len", 8))
    return moment_backbone_cls()(
        t5_config,
        seq_len=int(config.get("seq_len", 512)),
        patch_len=patch_len,
        stride=int(config.get("patch_stride_len", patch_len)),
    )


def load_moment(path: pathlib.Path, device: str) -> Any:
    """Loads MOMENT-1-small from ``config.json`` and ``model.safetensors``."""
    import safetensors.torch  # noqa: PLC0415 - optional extra.

    torch, _, _ = _torch()
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    network = moment_from_config(config)
    state = safetensors.torch.load_file(
        str(path / "model.safetensors"), device="cpu"
    )
    own = network.state_dict()
    filtered = {name: tensor for name, tensor in state.items() if name in own}
    missing, _ = network.load_state_dict(filtered, strict=False)
    unexpected = [name for name in missing if "embed_tokens" not in name]
    if unexpected:
        raise RuntimeError(f"missing MOMENT weights: {', '.join(unexpected)}")
    return network.to(device=device, dtype=torch.float32).eval()
