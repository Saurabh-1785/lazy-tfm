# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""A small seeded random TabICL classifier, served as the pinned one.

Upstream's own code runs on it, so a test of lazy's TabICL classifier needs
the tabicl package and torch but no download.
"""

import pytest

from lazy.models import _hub
from lazy.models import _weights


def no_download_but(monkeypatch, path):
    """Every checkpoint is ``path``, and no network is cached yet."""
    monkeypatch.setattr(_weights, "_NETWORKS", {})
    monkeypatch.setattr(
        _hub.Checkpoint, "download", lambda checkpoint, **kwargs: path
    )


TABICL = {
    "max_classes": 10,
    "num_quantiles": 999,
    "embed_dim": 16,
    "col_num_blocks": 1,
    "col_nhead": 2,
    "col_num_inds": 4,
    "col_affine": False,
    "col_feature_group": "same",
    "col_feature_group_size": 3,
    "col_target_aware": True,
    "col_ssmax": "qassmax-mlp-elementwise",
    "row_num_blocks": 1,
    "row_nhead": 2,
    "row_num_cls": 2,
    "row_rope_base": 100_000,
    "row_rope_interleaved": False,
    "icl_num_blocks": 1,
    "icl_nhead": 2,
    "icl_ssmax": "qassmax-mlp-elementwise",
    "ff_factor": 2,
    "dropout": 0.0,
    "activation": "gelu",
    "norm_first": True,
    "bias_free_ln": False,
    "recompute": False,
}
"""The v2 classifier's architecture (its checkpoint's config), made tiny."""


def install_tabicl(monkeypatch, folder):
    """Saves the network in ``folder`` and serves it as every checkpoint.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        folder: A directory for the checkpoint file.

    Returns:
        The checkpoint's path.
    """
    torch = pytest.importorskip("torch")
    model = pytest.importorskip("tabicl._model.tabicl")
    torch.manual_seed(0)
    network = model.TabICL(**TABICL)
    path = folder / "tabicl-classifier-v2-20260212.ckpt"
    torch.save({"config": TABICL, "state_dict": network.state_dict()}, path)
    no_download_but(monkeypatch, path)
    return path
