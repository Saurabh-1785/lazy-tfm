# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Pure-PyTorch MantisV2 spectral backbone loaded from pinned safetensors.

Lazy imports isolate ``torch`` and ``safetensors`` so :mod:`lazy` and test
collection succeed without optional packages installed.
"""

from __future__ import annotations

import functools
import json
import pathlib
from typing import Any

from lazy import _arrays

__all__ = ["load_mantis", "mantis_backbone_cls"]

_DEFAULT_SCALAR_SCALES = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4)


@functools.cache
def _torch() -> tuple[Any, Any, Any]:
    """Lazily imports ``torch``, ``torch.nn``, and ``torch.nn.functional``."""
    import torch  # noqa: PLC0415 - optional, heavy extra.
    from torch import nn  # noqa: PLC0415 - optional, heavy extra.
    from torch.nn import functional  # noqa: PLC0415 - optional, heavy extra.

    return torch, nn, functional


def _safe_std(centred: Any, dim: int, correction: int) -> Any:
    """Overflow-safe standard deviation using detached max-abs scaling."""
    scale = centred.detach().abs().amax(dim=dim, keepdim=True).clamp(min=1e-30)
    denom = max(centred.shape[dim] - correction, 1)
    scaled_var = (centred / scale).square().sum(dim=dim, keepdim=True) / denom
    return scale * _arrays.deviation(scaled_var, 0.0)


def _ts_scale(values: Any) -> Any:
    """Standardizes each spectrum per channel with finite zero-variance grad."""
    centred = values - values.mean(dim=2, keepdim=True)
    return centred / (_safe_std(centred, dim=2, correction=1) + 1e-5)


def _tokgen_forward(module: Any, spectra: Any) -> Any:
    """Runs differentiable multi-scale token generation on resized spectra."""
    torch, _, functional = _torch()
    patches = spectra.reshape(spectra.shape[0], module.num_patches, -1)
    mean_p = patches.mean(dim=-1, keepdim=True)
    stats = (mean_p, _safe_std(patches - mean_p, dim=-1, correction=1))
    diff_x = functional.pad(torch.diff(spectra, n=1, dim=2), (0, 1))
    scalar_embs = [
        encoder(stat)
        for encoder, stat in zip(module.scalar_encoders, stats, strict=True)
    ]
    raw_branches = (_ts_scale(diff_x), _ts_scale(spectra))
    pooled = []
    for conv, norm, branch in zip(
        module.convs, module.layer_norms, raw_branches, strict=True
    ):
        emb = norm(conv(branch))
        grouped = emb.reshape(
            emb.shape[0], module.num_patches, -1, emb.shape[2]
        )
        pooled.append(grouped.mean(dim=2))
    joined = torch.cat(
        [torch.cat(pooled, dim=-1), torch.cat(scalar_embs, dim=-1)], dim=-1
    )
    return module.linear_encoder(joined)


def _apply_rotary(target: Any, cos: Any, sin: Any, scale: Any) -> Any:
    """Applies precomputed rotary tables to leading RoPE dimensions."""
    torch, _, _ = _torch()
    dtype = target.dtype
    rot_dim = cos.shape[-1]
    head, tail = target[..., :rot_dim], target[..., rot_dim:]
    even, odd = head.reshape(*head.shape[:-1], -1, 2).unbind(dim=-1)
    rotated_half = torch.stack((-odd, even), dim=-1).reshape(*head.shape)
    rotated = (head * cos * scale) + (rotated_half * sin * scale)
    return torch.cat((rotated, tail), dim=-1).to(dtype)


def _attn_forward(
    module: Any, inputs: Any, rotary: tuple[Any, Any, Any, Any]
) -> Any:
    """Multi-head RoPE self-attention with shared per-pass rotary tables."""
    _, _, functional = _torch()
    batch_size, variate, seq_len, dim = inputs.shape
    flat = inputs.reshape(batch_size * variate, seq_len, dim)
    qkv = module.wQKV(flat).reshape(
        batch_size * variate, seq_len, 3, module.head_dim, module.num_heads
    )
    queries, keys, values = qkv.permute(2, 0, 4, 1, 3).unbind(dim=0)
    cos, sin, scale, inv_scale = rotary
    queries = _apply_rotary(queries, cos, sin, scale)
    keys = _apply_rotary(keys, cos, sin, inv_scale)
    attended = functional.scaled_dot_product_attention(
        queries, keys, values, attn_mask=None, dropout_p=0.0, is_causal=False
    )
    merged = attended.permute(0, 2, 1, 3).reshape(
        batch_size, variate, seq_len, module.num_heads * module.head_dim
    )
    return module.wO(merged)


@functools.cache
def _mantis_scalar_cls() -> type[Any]:
    """Builds multi-scale logarithmic scalar encoder for MantisV2."""
    import torch  # noqa: PLC0415 - optional, heavy extra.

    nn = torch.nn

    class _MantisScalarEncoder(torch.nn.Module):
        """Single-scale affine scalar encoder."""

        def __init__(self, scale: float, hidden_dim: int) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.empty((1, hidden_dim)))
            self.b = nn.Parameter(torch.empty((1, hidden_dim)))
            self.scale = scale
            self.layer_norm = nn.LayerNorm(hidden_dim, eps=1e-15)

        def forward(self, values: Any) -> Any:
            """Encodes scalar values at one logarithmic scale."""
            raw = values * self.w + self.scale * self.b
            centred = raw - raw.mean(dim=-1, keepdim=True)
            scale = centred.detach().abs().amax(dim=-1, keepdim=True)
            if bool((scale <= 1e15).all()):
                return self.layer_norm(raw)
            safe_scale = scale.clamp(min=1e-30)
            scaled = centred / safe_scale
            var = scaled.square().mean(dim=-1, keepdim=True)
            normed = scaled / _arrays.deviation(var, 0.0)
            zero_mask = scale <= 1e-30
            if bool(zero_mask.any()):
                normed = torch.where(
                    zero_mask, torch.zeros_like(normed), normed
                )
            return normed * self.layer_norm.weight + self.layer_norm.bias

    class _MantisMultiScaledScalarEncoder(torch.nn.Module):
        """Multi-scale scalar encoder weighting logarithmic magnitudes."""

        inv_scales: Any

        def __init__(
            self, scales: list[float], hidden_dim: int, epsilon: float
        ) -> None:
            super().__init__()
            scales_tensor = torch.tensor(scales, dtype=torch.float32)
            self.register_buffer("scales", scales_tensor)
            self.register_buffer(
                "inv_scales",
                1.0 / scales_tensor.reshape(1, -1),
                persistent=False,
            )
            self.epsilon = float(epsilon)
            self.encoders = nn.ModuleList(
                [_MantisScalarEncoder(float(s), hidden_dim) for s in scales]
            )

        def forward(self, values: Any) -> Any:
            """Encodes scalar summaries across multiple scales."""
            weights = (
                1.0
                / torch.log(
                    torch.matmul(values.abs(), self.inv_scales) + self.epsilon
                )
            ).abs()
            weights = (weights / weights.sum(dim=-1, keepdim=True)).unsqueeze(
                -1
            )
            encoded = torch.stack(
                [encoder(values) for encoder in self.encoders], dim=-2
            )
            return (encoded * weights).sum(dim=-2)

    return _MantisMultiScaledScalarEncoder


@functools.cache
def _mantis_tokgen_cls() -> type[Any]:
    """Builds differentiable MantisV2 token generator class."""
    import torch  # noqa: PLC0415 - optional, heavy extra.

    nn = torch.nn
    multi_scalar_cls = _mantis_scalar_cls()

    class _MantisConv(torch.nn.Module):
        """Convolutional channel projection returning tokens before norms."""

        def __init__(self, kernel_size: int, out_channels: int) -> None:
            super().__init__()
            self.conv = nn.Conv1d(
                1, out_channels, kernel_size, padding=kernel_size // 2
            )

        def forward(self, values: Any) -> Any:
            """Convolves 1D signals to (batch, length, channels)."""
            return self.conv(values).transpose(1, 2)

    class _MantisLinearEncoder(torch.nn.Module):
        """Linear mixing projection with layer normalization."""

        def __init__(self, in_dim: int, out_dim: int) -> None:
            super().__init__()
            self.linear = nn.Linear(in_dim, out_dim)
            self.layer_norm = nn.LayerNorm(out_dim, eps=1e-15)

        def forward(self, values: Any) -> Any:
            """Projects and normalizes patch representations."""
            return self.layer_norm(self.linear(values))

    class _MantisTokGen(torch.nn.Module):
        """MantisV2 token generator combining convolutions and patch stats."""

        def __init__(
            self,
            *,
            hidden_dim: int,
            num_patches: int,
            scalar_scales: list[float] | None,
            hidden_dim_scalar_enc: int,
            epsilon_scalar_enc: float,
            kernel_size: int,
        ) -> None:
            super().__init__()
            self.num_patches = num_patches
            scales = (
                list(_DEFAULT_SCALAR_SCALES)
                if scalar_scales is None
                else scalar_scales
            )
            self.convs = nn.ModuleList(
                [_MantisConv(kernel_size, hidden_dim) for _ in range(2)]
            )
            self.layer_norms = nn.ModuleList(
                [nn.LayerNorm(hidden_dim, eps=1e-5) for _ in range(2)]
            )
            self.scalar_encoders = nn.ModuleList(
                [
                    multi_scalar_cls(
                        scales, hidden_dim_scalar_enc, epsilon_scalar_enc
                    )
                    for _ in range(2)
                ]
            )
            self.linear_encoder = _MantisLinearEncoder(
                hidden_dim_scalar_enc * 2 + hidden_dim * 2, hidden_dim
            )

        def forward(self, spectra: Any) -> Any:
            """Turns resized spectra into differentiable patch tokens."""
            return _tokgen_forward(self, spectra)

    return _MantisTokGen


@functools.cache
def _mantis_rope_cls() -> type[Any]:
    """Builds time-aware rotary embedding class for MantisV2."""
    import torch  # noqa: PLC0415 - optional, heavy extra.

    class _MantisRoPE(torch.nn.Module):
        """Pure-PyTorch time-aware rotary embedding matching MantisV2."""

        freqs: Any
        scale: Any

        def __init__(
            self, dim: int, theta: float = 10000.0, scale_base: int = 512
        ) -> None:
            super().__init__()
            freqs = 1.0 / (
                theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)
            )
            scale = (torch.arange(0, dim, 2).float() + 0.4 * dim) / (1.4 * dim)
            self.scale_base = scale_base
            self.register_buffer("freqs", freqs, persistent=False)
            self.register_buffer("scale", scale, persistent=False)

        def tables(
            self, seq_len: int, device: Any, dtype: Any
        ) -> tuple[Any, Any, Any, Any]:
            """Computes rotary cosine, sine, scale, and inverse scale once."""
            positions = torch.arange(
                seq_len, device=device, dtype=self.freqs.dtype
            )
            angles = torch.stack(
                [positions.unsqueeze(-1) * self.freqs] * 2, dim=-1
            ).reshape(seq_len, -1)
            power = (
                positions - positions.max(-1).values.unsqueeze(-1) // 2
            ) / self.scale_base
            scale = torch.cat([self.scale ** power.unsqueeze(-1)] * 2, dim=-1)
            scale_t = scale.to(dtype)
            return angles.cos(), angles.sin(), scale_t, scale_t**-1

    return _MantisRoPE


@functools.cache
def _mantis_norms_and_attn() -> tuple[type[Any], type[Any], type[Any]]:
    """Builds MantisV2 RMSNorm, SwiGLU, and RoPE attention classes."""
    import torch  # noqa: PLC0415 - optional, heavy extra.

    nn = torch.nn
    functional = nn.functional

    class _MantisRMSNorm(torch.nn.Module):
        """Root-mean-square layer normalization."""

        def __init__(self, dim: int, eps: float = 1e-8) -> None:
            super().__init__()
            self.eps = eps
            self.scale = nn.Parameter(torch.ones(dim))

        def forward(self, values: Any) -> Any:
            """Scales ``values`` by reciprocal root mean square."""
            norm = values / torch.sqrt(
                (values * values).mean(dim=-1, keepdim=True) + self.eps
            )
            return norm * self.scale

    class _MantisSwiGLU(torch.nn.Module):
        """SwiGLU feed-forward activation."""

        def forward(self, values: Any) -> Any:
            """Applies SiLU gate on split tensor halves."""
            gate, val = values.chunk(2, dim=-1)
            return functional.silu(gate) * val

    class _MantisAttn(torch.nn.Module):
        """Multi-head self-attention with RoPE for MantisV2."""

        def __init__(
            self,
            *,
            embed_dim: int,
            num_heads: int,
            rotary_emb: Any,
            dim_head: int,
        ) -> None:
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = dim_head
            self.rotary_emb = rotary_emb
            self.wQKV = nn.Linear(embed_dim, dim_head * num_heads * 3)
            self.wO = nn.Linear(dim_head * num_heads, embed_dim)

        def forward(
            self, inputs: Any, rotary: tuple[Any, Any, Any, Any]
        ) -> Any:
            """Applies bidirectional RoPE self-attention across tokens."""
            return _attn_forward(self, inputs, rotary)

    return _MantisRMSNorm, _MantisSwiGLU, _MantisAttn


@functools.cache
def _mantis_layer_cls() -> type[Any]:
    """Builds pre-norm residual Transformer layer class for MantisV2."""
    import torch  # noqa: PLC0415 - optional, heavy extra.

    nn = torch.nn
    rms_cls, swiglu_cls, attn_cls = _mantis_norms_and_attn()

    class _MantisLayer(torch.nn.Module):
        """Pre-norm residual Transformer layer for MantisV2."""

        def __init__(
            self,
            *,
            embed_dim: int,
            num_heads: int,
            mlp_dim: int,
            dropout: float,
            rotary_emb: Any,
            dim_head: int,
        ) -> None:
            super().__init__()
            self.norm1 = rms_cls(embed_dim)
            self.norm2 = rms_cls(embed_dim)
            self.attention = attn_cls(
                embed_dim=embed_dim,
                num_heads=num_heads,
                rotary_emb=rotary_emb,
                dim_head=dim_head,
            )
            self.mlp = nn.Sequential(
                nn.Linear(embed_dim, 2 * mlp_dim),
                swiglu_cls(),
                nn.Linear(mlp_dim, embed_dim),
                nn.Dropout(dropout),
            )

        def forward(
            self, inputs: Any, rotary: tuple[Any, Any, Any, Any]
        ) -> Any:
            """Evaluates attention followed by gated MLP residual blocks."""
            hidden = inputs + self.attention(self.norm1(inputs), rotary)
            return hidden + self.mlp(self.norm2(hidden))

    return _MantisLayer


@functools.cache
def _mantis_transformer_unit_cls() -> type[Any]:
    """Builds Transformer unit with learned CLS token for MantisV2."""
    import torch  # noqa: PLC0415 - optional, heavy extra.

    nn = torch.nn
    rope_cls = _mantis_rope_cls()
    layer_cls = _mantis_layer_cls()

    class _MantisTransformer(torch.nn.Module):
        """Transformer encoder stack with shared rotary embedding."""

        def __init__(
            self,
            *,
            num_layers: int,
            embed_dim: int,
            num_heads: int,
            mlp_dim: int,
            dropout: float,
            dim_head: int,
        ) -> None:
            super().__init__()
            self.rotary_emb = rope_cls(embed_dim // num_heads)
            self.layers = nn.ModuleList(
                [
                    layer_cls(
                        embed_dim=embed_dim,
                        num_heads=num_heads,
                        mlp_dim=mlp_dim,
                        dropout=dropout,
                        rotary_emb=self.rotary_emb,
                        dim_head=dim_head,
                    )
                    for _ in range(num_layers)
                ]
            )

        def forward(self, inputs: Any) -> Any:
            """Runs every Transformer layer and returns the final states."""
            rotary = self.rotary_emb.tables(
                inputs.shape[2], inputs.device, inputs.dtype
            )
            hidden = inputs
            for layer in self.layers:
                hidden = layer(hidden, rotary)
            return hidden

    class _MantisTransformerUnit(torch.nn.Module):
        """Holds the learned CLS token and Transformer stack."""

        def __init__(
            self,
            *,
            hidden_dim: int,
            num_layers: int,
            num_heads: int,
            mlp_dim: int,
            dim_head: int,
            dropout: float,
        ) -> None:
            super().__init__()
            self.cls_token = nn.Parameter(torch.zeros(hidden_dim))
            self.transformer = _MantisTransformer(
                num_layers=num_layers,
                embed_dim=hidden_dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim,
                dropout=dropout,
                dim_head=dim_head,
            )

    return _MantisTransformerUnit


@functools.cache
def mantis_backbone_cls() -> type[Any]:
    """Builds the differentiable MantisV2 encoder class."""
    import torch  # noqa: PLC0415 - optional, heavy extra.

    nn = torch.nn
    functional = nn.functional
    tokgen_cls = _mantis_tokgen_cls()
    unit_cls = _mantis_transformer_unit_cls()

    class _MantisV2Backbone(torch.nn.Module):
        """Differentiable MantisV2 patch encoder backed by safetensors."""

        def __init__(self, config: dict[str, Any]) -> None:
            super().__init__()
            self.hidden_dim = int(config.get("hidden_dim", 256))
            self.num_patches = int(config.get("num_patches", 32))
            self.seq_len = int(config.get("seq_len", 512))
            self.tokgen_unit = tokgen_cls(
                hidden_dim=self.hidden_dim,
                num_patches=self.num_patches,
                scalar_scales=config.get("scalar_scales"),
                hidden_dim_scalar_enc=int(
                    config.get("hidden_dim_scalar_enc", 32)
                ),
                epsilon_scalar_enc=float(config.get("epsilon_scalar_enc", 1.1)),
                kernel_size=int(config.get("kernel_size", 41)),
            )
            self.transf_unit = unit_cls(
                hidden_dim=self.hidden_dim,
                num_layers=int(config.get("transf_depth", 6)),
                num_heads=int(config.get("transf_num_heads", 8)),
                mlp_dim=int(config.get("transf_mlp_dim", 512)),
                dim_head=int(config.get("transf_dim_head", 32)),
                dropout=float(config.get("transf_dropout", 0.1)),
            )
            self.prj = nn.Sequential(
                nn.LayerNorm(self.hidden_dim),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            )

        def tokens(self, spectra: Any) -> Any:
            """Encodes spectra into patch tokens of shape (n, patches, dim)."""
            resized = functional.interpolate(
                spectra.unsqueeze(1),
                size=self.seq_len,
                mode="linear",
                align_corners=False,
            )
            tokens = self.tokgen_unit(resized)
            cls_tokens = self.transf_unit.cls_token.view(1, 1, -1).expand(
                tokens.shape[0], -1, -1
            )
            seq_in = torch.cat([tokens, cls_tokens], dim=1)[:, None, :, :]
            return self.transf_unit.transformer(seq_in)[:, 0, :-1, :]

    return _MantisV2Backbone


def load_mantis(path: pathlib.Path, device: str) -> Any:
    """Loads MantisV2 weights from ``config.json`` and ``model.safetensors``."""
    import safetensors.torch  # noqa: PLC0415 - optional extra.

    torch, _, _ = _torch()
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    network = mantis_backbone_cls()(config)
    state = safetensors.torch.load_file(
        str(path / "model.safetensors"), device="cpu"
    )
    network.load_state_dict(state, strict=True)
    return network.to(device=device, dtype=torch.float32).eval()
