# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Small seeded classifier networks for upstream parity tests without downloads.

Upstream's own code runs on them, so tests need each backend's optional
package and torch (and LimiX's source tree for LimiX) but no hub weights.
"""

import functools
import json

import fakes.causilo
import limix_skip
import pytest

from lazy.models import _hub
from lazy.models import _kumo_draws
from lazy.models import _limix_source
from lazy.models import _limix_stream
from lazy.models import _weights
from lazy.models import causilo
from lazy.models import kumo
from lazy.models import tabpfn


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
    _seed_parameters(torch, network)
    path = folder / "tabicl-classifier-v2-20260212.ckpt"
    torch.save({"config": TABICL, "state_dict": network.state_dict()}, path)
    no_download_but(monkeypatch, path)
    return path


KUMO_TINY = {
    "cell_channels": 8,
    "num_embedding_layers": 1,
    "num_embedding_heads": 2,
    "num_inducing_points": 4,
    "group_size": 3,
    "num_frequencies": 4,
    "num_readout_tokens": 2,
    "icl_channels": 16,
    "num_icl_layers": 1,
    "num_icl_heads": 2,
}
"""Tiny Kumo ``_KumoTabular`` architecture for CPU upstream parity tests."""


LIMIX_TINY = {
    "preprocess_config_x": {
        "num_features": 2,
        "nan_handling_enabled": True,
        "normalize_on_train_only": True,
        "normalize_x": True,
        "remove_outliers": False,
        "normalize_by_used_features": True,
    },
    "encoder_config_x": {
        "num_features": 2,
        "embedding_size": 16,
        "mask_embedding_size": 12,
        "encoder_use_bias": True,
        "feature_embedding_type": "mask_embedding",
        "numeric_embed_type": "linear",
        "use_feature_group_encoder": True,
        "feature_group_encoder_hidden_dim": 12,
        "feature_fusion_network_type": "original",
        "use_feature_mask_indicator": False,
        "mask_indicator_embed_dim": 12,
        "emb_mlp_hidden_dim_ratio": 0.5,
        "mask_token_emb_type": "uniform_mask_emb_type",
    },
    "encoder_config_y": {
        "num_inputs": 1,
        "num_features": 2,
        "embedding_size": 16,
        "nan_handling_y_encoder": True,
        "max_num_classes": 10,
        "cls_y_encoder_type": "emby_embedding",
        "y_encoder_type": "none_embedding",
        "reg_y_numeric_embed_type": "MLP_GELU_postnorm",
        "cls_emb_learning_scalar": False,
        "cls_y_numeric_embed_type": "linear",
        "emb_mlp_hidden_dim_ratio": 0.5,
        "mask_indicator_embed_dim": 16,
        "reg_y_mask_indicator_type": "linear",
        "mask_token_emb_type": "uniform_mask_emb_type",
        "cls_random_mapping": False,
    },
    "decoder_config": {"num_classes": 10},
    "feature_positional_embedding_type": "subspace",
    "nlayers": 1,
    "nhead": 2,
    "embed_dim": 16,
    "hid_dim": 32,
    "tf_mlp_layer_type": "gated",
    "tf_mlp_activation_fuction": "gelu",
    "tf_mlp_use_bias": False,
    "tf_attention_layer_type": "bert",
    "tf_attention_use_bias": False,
    "tf_norm_type": "rmsnorm",
    "rmsnorm_impl": "triton",
    "tf_layer_norm_use_elementwise_affine": False,
    "features_per_group": 2,
    "pre_norm": True,
    "all_norm": True,
    "enable_mask_feature_pred": False,
    "enable_classification_y_pred": True,
    "enable_regression_y_pred": True,
    "num_buckets": 11,
    "decoder_hidden_dim": 32,
    "cls_y_decoder_type": "Free_MLP",
    "cls_y_decoder_mlp_pattern": "linear-32_GELU_linear-10",
    "reg_y_decoder_type": "Free_MLP",
    "reg_y_decoder_mlp_pattern": "linear-32_GELU_linear-11",
    "feature_emb_layer": 0,
    "reg_y_emb_layer": 0,
    "cls_y_emb_layer": 0,
    "feature_attention_pipeline": "decoupled",
    "dsti_y_token_aggregation": "concat_linear",
    "dsti_use_qk_norm": True,
    "dsti_use_softmax_scaling_mlp": True,
    "dsti_use_updated_x_for_y": True,
    "separate_x_y_ffn": True,
    "add_task_type": True,
    "tf_mlp_hidden_size_ratio": 2.672,
    "tf_mlp_hidden_size_2_even": True,
    "induce_use_qk_norm": True,
    "induce_use_softmax_scaling_mlp": True,
    "model_structure_config": {
        "nlayers": 1,
        "layers": [
            {
                "layer_idx": 0,
                "arch": "smf",
                "emsize": 16,
                "nhead": 2,
                "nhid_factor": 2,
                "hid_dim": 32,
                "activation": "gelu",
                "dropout": 0.0,
                "pre_norm": True,
                "all_norm": True,
            }
        ],
    },
}
"""Minimal LimiX-2 ``FeaturesTransformer`` configuration for CI tests."""


def _seed_parameters(torch, network):
    """Fills ``network`` parameters with fan-in scaled seeded normal values."""
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in network.parameters():
            fan_in = parameter.shape[-1] if parameter.ndim > 1 else 1
            parameter.copy_(
                torch.randn(parameter.shape, generator=generator) / fan_in**0.5
            )


def install_tabfm(monkeypatch, folder):
    """Installs a seeded random TabFM network as every loaded checkpoint.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        folder: A directory for the placeholder checkpoint directory.

    Returns:
        The placeholder checkpoint directory.
    """
    upstream = pytest.importorskip("tabfm")
    torch = pytest.importorskip("torch")
    model = pytest.importorskip("tabfm.src.pytorch.model")
    torch.manual_seed(0)
    network = model.TabFM(embed_dim=8, max_classes=10, is_classifier=True)
    _seed_parameters(torch, network)
    with torch.no_grad():
        gen = torch.Generator().manual_seed(0)
        network.cell_embedder.fourier_frequencies.normal_(generator=gen)
        network.cell_embedder.fourier_frequencies_cat.normal_(generator=gen)
    network.eval()
    path = folder / "tabfm-tiny"
    path.mkdir(parents=True, exist_ok=True)

    def load(
        model_type="classification",
        checkpoint_path=None,
        *,
        device=None,
        dtype=None,
        use_cache=True,
    ):
        del model_type, checkpoint_path, dtype, use_cache
        return network.to(device or "cpu").eval()

    monkeypatch.setattr(upstream.tabfm_v1_0_0_pytorch, "load", load)
    no_download_but(monkeypatch, path)
    return path


def install_causilo(monkeypatch, folder, version="v1.0"):
    """Installs seeded random Causilo networks for both tasks.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        folder: An empty directory to hold ``regressor/`` and
            ``classifier/`` tags.
        version: ``"v1.0"`` or ``"v1.5"``.

    Returns:
        ``folder``, serving as the snapshot directory.
    """
    pytest.importorskip("causilo")
    torch = pytest.importorskip("torch")
    release = version.removeprefix("v")
    for sub in ("regressor", "classifier"):
        head_dir = folder / sub
        head_dir.mkdir(parents=True, exist_ok=True)
        (head_dir / "config.json").write_text(
            json.dumps({"architecture": f"causilo-v{release}"})
        )
        (head_dir / "model.safetensors").write_bytes(b"")

    def _class_network():
        if release == "1.0":
            from causilo.v1_0 import model as cm10  # noqa: PLC0415

            return cm10.Model(
                cm10.ModelConfig(
                    **{
                        **fakes.causilo.SMALL_CONFIG,
                        "task": "classification",
                        "outputs": 10,
                    }
                )
            )
        from causilo.v1_5.nn import model as cm15  # noqa: PLC0415
        from causilo.v1_5.nn import model_config as cc15  # noqa: PLC0415

        return cm15.Model(
            cc15.ModelConfig(
                **{**fakes.causilo.SMALL_CONFIG_15, "max_classes": 10}
            )
        )

    def load(path, model_version, device, bf16_output, *, task="regression"):
        del path, bf16_output
        assert model_version == release
        if task == "classification":
            network = _class_network()
            _seed_parameters(torch, network)
        else:
            network, head = fakes.causilo._small_network(release)
            _seed_parameters(torch, network)
            levels = torch.linspace(0.001, 0.999, causilo._N_QUANTILES)
            with torch.no_grad():
                head.output.bias.copy_(3 * torch.special.ndtri(levels))
        return network.eval().to(device)

    no_download_but(monkeypatch, folder)
    monkeypatch.setattr(causilo, "_load_network", load)
    return folder


def install_kumo(monkeypatch, folder):
    """Installs seeded random Kumo networks for both tasks.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        folder: A directory for the placeholder checkpoint file.

    Returns:
        The placeholder checkpoint path.
    """
    sdm = pytest.importorskip("sdm")
    model = pytest.importorskip("sdm.models.kumo.tabular.model")
    torch = pytest.importorskip("torch")
    path = folder / "kumo-tiny.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")

    def load(sdm_mod, checkpoint_path, size, device, *, task="regression"):
        del sdm_mod, checkpoint_path, size
        network = sdm.models.KumoTabular(
            task=task, size="small", pretrained=False, device="meta"
        )
        counts = (
            {"num_classes": 10, "num_quantiles": 0}
            if task == "classification"
            else {"num_classes": 0, "num_quantiles": kumo._N_QUANTILES}
        )
        network.models[task] = model._KumoTabular(**counts, **KUMO_TINY)
        _seed_parameters(torch, network)
        if task == "classification":
            network.ecoc = _kumo_draws.ECOC(max_classes=10)
        return network.to(device).eval()

    no_download_but(monkeypatch, path)
    monkeypatch.setattr(kumo, "_load_network", load)
    return path


def install_limix(monkeypatch, folder):
    """Installs a seeded random LimiX-2 network with a classification head.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        folder: A directory for the placeholder checkpoint file.

    Returns:
        The placeholder checkpoint path.
    """
    torch = pytest.importorskip("torch")
    if not limix_skip.source_present():
        pytest.skip("needs LimiX's source")
    source = _limix_source.load()
    torch.manual_seed(0)
    network = source.loading.build_model(LIMIX_TINY).eval()
    network._reg_borders = torch.linspace(-3.0, 3.0, 12)
    network.add_embeddings = functools.partial(
        _limix_stream._add_embeddings,
        network.feature_positional_embedding,
    )
    path = folder / "LimiX-2.ckpt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")

    def load(checkpoint, device):
        del checkpoint
        return network.to(device).eval()

    no_download_but(monkeypatch, path)
    monkeypatch.setattr(_limix_stream, "load_network", load)
    return path


def install_tabpfn(monkeypatch, folder):
    """Installs a seeded random TabPFN v3.5 network for offline parity tests.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        folder: A directory for the placeholder checkpoint file.

    Returns:
        The seeded random network.
    """
    torch = pytest.importorskip("torch")
    architecture = pytest.importorskip("tabpfn.architectures.tabpfn_v3_5")
    inference_config = pytest.importorskip("tabpfn.inference_config")
    configs = pytest.importorskip("tabpfn.preprocessing.configs")
    config = architecture.TabPFNV3p5Config(
        max_num_classes=160,
        num_buckets=100,
        embed_dim=16,
        dist_embed_num_blocks=1,
        dist_embed_num_heads=2,
        dist_embed_num_inducing_points=4,
        feature_group_size=3,
        feat_agg_num_blocks=1,
        feat_agg_num_heads=2,
        feat_agg_num_cls_tokens=2,
        nlayers=1,
        icl_num_heads=2,
        decoder_head_dim=8,
        decoder_num_heads=2,
        ff_factor=2,
        softmax_scaling_mlp_hidden_dim=8,
        fourier_encoding_num_frequencies=4,
        cell_ecdf_num_frequencies=2,
        cell_ecdf_num_buckets=64,
    )
    torch.manual_seed(0)
    network = architecture.get_architecture(config).eval()
    _seed_parameters(torch, network)
    recipe = {
        **tabpfn._RECIPES["v3.5"],
        **tabpfn._CLASS_RECIPES["v3.5"],
    }
    recipe["PREPROCESS_TRANSFORMS"] = [
        configs.PreprocessorConfig(**fields)
        for fields in recipe["PREPROCESS_TRANSFORMS"]
    ]
    stored = inference_config.InferenceConfig(**recipe)
    path = folder / "tabpfn-v3.5-20260909.safetensors"
    path.write_bytes(b"")
    no_download_but(monkeypatch, path)
    monkeypatch.setattr(
        tabpfn.TabPFNBarDistribution,
        "_read_network",
        lambda self, load, checkpoint: ([network], [config], None, stored),
    )
    return network
