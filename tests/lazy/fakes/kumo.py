# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Kumo Tabular with upstream's recipe machinery and a fake network.

The network is replaced by a subclass of upstream's ``ICLModel`` whose
forward pass answers from the processed features alone, so the backend's own
code and upstream's preprocessing, ensembling and context cache all run as
they do on the real model. It needs the sdm package, so it skips without it.

It replaces the private lazy names in ``LAZY_SEAMS``.
"""

import pathlib

import numpy as np
import pytest

import fakes
from lazy.models import _hub
from lazy.models import kumo

LAZY_SEAMS = (
    "lazy.models.kumo._load_network",
    "lazy.models.kumo._N_QUANTILES",
)
"""The private lazy names that :func:`install` replaces."""

SETTINGS = {"version": "v1-small", "n_estimators": 2}
"""Small enough for the behavioral suite; v1-small, the CPU-friendly size."""

SPREAD = np.linspace(-1.5, 1.5, 9)
"""Where the fake's quantiles sit, in standardized units of the target."""


def import_sdm():
    """Imports the sdm package Kumo needs, or skips the test.

    Returns:
        The ``sdm`` module.
    """
    try:
        return kumo.KumoQuantile()._import_backend()
    except ImportError as error:
        pytest.skip(f"Kumo is not usable here: {error}")


def _network_class(sdm, torch):
    """A stand-in for ``sdm.models.KumoTabular``, built on upstream's base."""

    class _ClassHead(torch.nn.Module):
        """Ten-class head for the fake network, also exercised under ECOC."""

        max_classes = 10

        def forward(self, x, y, *, categorical_mask, cache=None):
            del categorical_mask  # Unused: every column counts alike.
            if x.dim() > 2:
                # Contiguous per member so layout never alters sums.
                x = x.contiguous()
            if cache is not None and cache.is_replaying:
                ctx = cache["context"]
                ctx_y = cache["y"]
                queries = x
            else:
                n_context = y.size(-1)
                ctx, queries = x[..., :n_context, :], x[..., n_context:, :]
                ctx_y = y
                if cache is not None and cache.is_recording:
                    cache["context"] = ctx
                    cache["y"] = ctx_y
            centre = ctx.nanmean(dim=(-2, -1), keepdim=True)
            present = ~ctx.isnan()
            deviation = torch.where(present, ctx - centre, 0.0)
            spread = (
                (
                    deviation.square().sum(dim=(-2, -1), keepdim=True)
                    / present.sum(dim=(-2, -1), keepdim=True)
                )
                .sqrt()
                .clamp(min=1e-6)
            )
            ctx_sig = torch.tanh(
                torch.nan_to_num(
                    (ctx.nanmean(-1, keepdim=True) - centre) / spread
                )
            )
            q_sig = torch.tanh(
                torch.nan_to_num(
                    (queries.nanmean(-1, keepdim=True) - centre) / spread
                )
            )
            one_hot = (
                ctx_y[..., None]
                == torch.arange(
                    self.max_classes, device=ctx.device, dtype=ctx_y.dtype
                )
            ).to(ctx.dtype)
            counts = one_hot.sum(dim=-2, keepdim=True)
            means = (one_hot * ctx_sig).sum(
                dim=-2, keepdim=True
            ) / counts.clamp(min=1)
            logits = -4.0 * (q_sig - means) ** 2
            # Very negative logits keep absent code classes out of ECOC.
            return torch.where(counts > 0, logits, -30.0)

    class Network(sdm.models.ICLModel):
        supported_feature_stypes = frozenset({sdm.Stype.numerical})
        supported_target_stypes = frozenset(
            {sdm.Stype.numerical, sdm.Stype.categorical}
        )
        supports_multi_target = False
        supports_context_only_columns = False
        supports_related_tables = False

        recorder = None
        """Set by :func:`install`."""

        def __init__(self, task="regression"):
            super().__init__(task=task)
            self.weight = torch.nn.Parameter(torch.zeros(1))
            if task == "classification":
                self.ecoc = sdm.models.base.ecoc.ECOC(max_classes=10)
                self._cls_head = _ClassHead()
            # Per forward pass, the processed names of the columns the
            # network is told are categorical.
            self.categorical = []

        @classmethod
        def default_recipe(cls):
            raise AssertionError("the backend passes its own recipe")

        def fit(self, x, y, **kwargs):
            self._record(x, y, kwargs["generator"])
            return super().fit(x, y, **kwargs)

        def forward(self, x_context, y_context, x_query, **kwargs):
            self._record(x_context, y_context, kwargs["generator"])
            return super().forward(x_context, y_context, x_query, **kwargs)

        def _record(self, x, y, generator):
            if isinstance(x, sdm.TableTensor):
                codes = x.categorical.code.to(x.numerical.dtype)
                x = torch.cat([x.numerical, codes], dim=-1)
            if isinstance(y, sdm.TableTensor):
                targets = (
                    y.categorical.categories[0][y.categorical.code[:, 0]]
                    if y.categorical.size(-1) > 0
                    else y.numerical[:, 0]
                )
            else:
                targets = y[:, 0]
            self.recorder.add(
                generator.initial_seed(),
                rows=fakes.row_ids(x.cpu().numpy()),
                y=targets.cpu().numpy(),
            )

        def _forward(
            self,
            x_context,
            y_context,
            x_query,
            x_context_only,
            related_context_tables,
            related_query_tables,
            cache,
            generator,
            *,
            categorical_mask,
            **kwargs,
        ):
            del x_context_only, related_context_tables
            del related_query_tables, kwargs  # Unused.
            names = (x_query if x_context is None else x_context).columns[
                sdm.Stype.numerical
            ]
            marked = zip(names, categorical_mask.tolist(), strict=True)
            self.categorical.append({name for name, cat in marked if cat})
            if y_context is not None and y_context.categorical.size(-1) > 0:
                y_codes = y_context.categorical.code.squeeze(-1)
                classes = y_context.categorical.categories[0]
            else:
                classes = None if cache is None else cache.get("classes")
                y_codes = None

            if classes is not None:
                if x_context is not None:
                    full_x = (
                        x_context.numerical
                        if x_query is None
                        else torch.cat(
                            [x_context.numerical, x_query.numerical], dim=-2
                        )
                    )
                    y_in = y_codes
                else:
                    full_x = x_query.numerical
                    y_in = full_x.new_empty(
                        (*full_x.size()[:-2], 0), dtype=torch.int64
                    )
                if cache is not None and cache.is_replaying:
                    columns = cache["class_columns"]
                else:
                    columns = tuple(str(i) for i in classes.tolist())
                if cache is not None and cache.is_recording:
                    cache["class_columns"] = columns
                out = self.ecoc(
                    model=self._cls_head,
                    x=full_x,
                    y=y_in,
                    num_classes=len(classes),
                    num_members=full_x.size(0) if full_x.dim() > 2 else 1,
                    cache=cache,
                    generator=generator,
                    categorical_mask=categorical_mask,
                )
                return sdm.TableTensor(
                    columns={sdm.Stype.numerical: columns}, numerical=out
                )

            if x_context is not None:
                context = x_context.numerical
                if cache is not None and cache.is_recording:
                    cache["context"] = context
            else:
                context = cache["context"]
            if x_query is None:
                return None  # A fit records its context and answers nothing.
            # Contiguous, so that a reduction rounds the same whatever the
            # layout of the table it was handed (a bag's columns are a view).
            context = context.contiguous()
            queries = x_query.numerical.contiguous()
            # Missing values reach the network, which ignores them here and
            # gives them no gradient, nor NaN gradients to the rest.
            centre = context.nanmean(dim=(-2, -1), keepdim=True)
            present = ~context.isnan()
            deviation = torch.where(present, context - centre, 0.0)
            spread = (
                (
                    deviation.square().sum(dim=(-2, -1), keepdim=True)
                    / present.sum(dim=(-2, -1), keepdim=True)
                )
                .sqrt()
                .clamp(min=1e-6)
            )
            signal = torch.tanh(
                torch.nan_to_num(
                    (queries.nanmean(-1, keepdim=True) - centre) / spread
                )
            )
            out = signal + torch.as_tensor(SPREAD, dtype=queries.dtype)
            return sdm.TableTensor(
                columns={
                    sdm.Stype.numerical: [f"q{i}" for i in range(SPREAD.size)]
                },
                numerical=out,
            )

    return Network


def install(monkeypatch, recorder):
    """Installs the fake; see the module docstring.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        recorder: Records each group's rows and standardized targets, keyed
            by its seed.

    Returns:
        :class:`lazy.models.kumo.KumoQuantile`.
    """
    sdm = import_sdm()
    torch = pytest.importorskip("torch")
    network = _network_class(sdm, torch)
    monkeypatch.setattr(network, "recorder", recorder)

    def load(sdm, path, size, device, *, task="regression"):
        """Loads from ``path``, which must be where the hub puts it now."""
        del sdm  # Unused: nothing is read.
        version = {size: version for version, size in kumo.SIZES.items()}
        key = version[size]
        if task == "classification":
            key = f"{key}:classifier"
        found = _hub.get_checkpoint("kumo", key).download()
        if pathlib.Path(path) != found:
            raise FileNotFoundError(f"no checkpoint at {path}")
        recorder.loads.append(device)
        return network(task=task).to(device).eval()

    fakes.patch(
        monkeypatch,
        LAZY_SEAMS,
        {
            "lazy.models.kumo._load_network": load,
            "lazy.models.kumo._N_QUANTILES": SPREAD.size,
        },
    )
    return kumo.KumoQuantile
