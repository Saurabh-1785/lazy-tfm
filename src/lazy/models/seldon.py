# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Target distributions from Seldon's quantile regression head.

Seldon (Neuralk-AI 2026) is an in-context tabular foundation model whose
regressor predicts 999 quantiles of the target per query row, at the levels
0.001 to 0.999. Two sizes are this backend's versions: ``"seldon"``, the
default, and ``"seldon-mini"``, a smaller network. The ``neuralk-oss``
package runs them, and :class:`SeldonQuantile` returns the quantiles as a
:class:`~lazy.distributions.QuantileDistribution`. Seldon is supported on an
experimental basis: its weights are gated on the Hugging Face Hub, and its
package conflicts with the ``kumo`` extra.

Each member group runs as one fitted ``neuralk_oss.SeldonICL``, upstream's
model behind its preprocessing and ensembling, with upstream's preprocessing
recipe (``neuralk_oss.SeldonRecipe``). Every setting of the recipe, and of
how upstream's ``SeldonRegressor`` runs it, is pinned per version
(:data:`_RECIPES`), never left to the installed package. The network is
loaded once from the pinned checkpoint and handed to every group
(:meth:`SeldonQuantile._network`), so upstream neither downloads nor reads
the weights again.

``transforms="auto"`` is Seldon's own recipe: each column is standardized in
float64 and clipped at 100 standard deviations, and the members cycle
through no transform, a Yeo-Johnson power transform, a robust scaling
soft-clipped at 3, and a Gaussian rank transform, each followed by a clip at
4 standard deviations. Each member flips the sign of a random half of the
numerical columns and, with probability 1/2, of the target, and permutes the
columns by a Latin square. The first half of the members read each
categorical column's codes in the order of its categories, the others in a
random order per column. The members' sorted quantiles combine by a mean
that drops a fifth of the members from each tail, and the result is clamped
to the context targets' range widened by a tenth of it on each side, as
Neuralk's released configuration does. Under an explicit ``transforms``,
only ``none`` is Seldon's own, and lazy applies every other transform; the
rest of the recipe stays. Groups, which bagged members and scaffolded
transforms make, combine by a mean of their quantile functions weighted by
their members.

What lazy changes in how upstream's ``SeldonRegressor`` would run: every
column's type is lazy's (``categorical_features``), where upstream would read
a numeric column of few distinct values as categorical; every context row
reaches every member, where upstream would sample 200,000 rows per member
from a larger context; the target is standardized in float64 before
upstream reads it in float32, and the quantiles are mapped back in float64;
and the random draws of the recipe come from a CPU generator
(:mod:`lazy.models._kumo_draws`), so that they are the same on every
device.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
import pathlib
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from lazy import _typing
from lazy import distributions
from lazy import grid as grid_lib
from lazy.models import _device
from lazy.models import _ensemble
from lazy.models import _kumo_draws
from lazy.models import _locks
from lazy.models import _members
from lazy.models import _progress
from lazy.models import _quantile_head

__all__ = ["SeldonQuantile"]

_N_QUANTILES = 999
"""The quantiles upstream's regression head returns per row, at the levels 0.001
to 0.999 (``num_quantiles`` in both checkpoints' config.json).
"""

_SELDON_RECIPE: dict[str, Any] = {
    "transforms": ("identity", "power", "robust", "rank_gaussian"),
    "half_shuffle": True,
    "flip_sign": True,
    "feature_shuffle": "latin",
    "max_features": 500,
    "cut_features": True,
    "standardize_eps": 1e-6,
    "clip_value": 100.0,
    "rank_gaussian_knots": 8192,
    "clip_sigma": 4.0,
    "category_count_min_cardinality": 50,
}
"""Every argument of ``neuralk_oss.SeldonRecipe`` that a regressor reads:
``half_shuffle`` from the packaged ``configs/seldon-regressor.yaml`` and
``seldon-mini-regressor.yaml``, the others its defaults. ``feature_shuffle``
applies when the members' columns are shuffled.
"""

_RECIPES: dict[str, dict[str, Any]] = {
    version: {
        "recipe": _SELDON_RECIPE,
        # The packaged configs' clamp of the quantiles, in units of the
        # context targets' range.
        "clip_margin": 0.1,
        # SeldonRegressor's amp: float16 autocast on CUDA.
        "autocast": "float16",
        "cudnn_attention": False,
        "query_chunk_size": 8192,
        # GiB of context encodings kept over a group's members.
        "max_cache_gb": 8.0,
    }
    for version in ("seldon", "seldon-mini")
}
"""Each version's settings, read from neuralk-oss 0.4.0: the recipe, and the
arguments of upstream's ``SeldonRegressor`` with which its packaged
configuration runs it. ``clip_margin`` changes an answer; the others change
it only by float rounding.
"""


class SeldonQuantile(
    _quantile_head.QuantileHead, _ensemble.ContextEnsembleEstimator
):
    """Target distributions from the quantiles Seldon predicts.

    The parameters every backend shares mean what :doc:`/guide/interface`
    states; each entry below adds only what differs on Seldon.

    Args:
        version: Which size to load: ``"seldon"`` (215 million parameters)
            or ``"seldon-mini"`` (28 million).
        n_estimators: Ensemble members. Neuralk's packaged configuration
            runs 4.
        transforms: Per-member feature transforms; see the module
            docstring.
        feature_shuffle: Upstream's Latin-square column shuffle. A member
            that runs on its own, bagged or with a subset of the columns
            (``max_features``), has its columns permuted by lazy instead.
        bag_size: Context rows per member. Scaffolded: each bag runs as an
            ensemble of one, with its preprocessing, target standardization
            and clamp fitted on the bag.
        kv_cache: Upstream's cache of the encoded context, recorded at fit
            up to 8 GiB per group; False encodes the context again for every
            chunk of queries.
        y_grid: Default output grid; the native grid has 1,000 equal bins
            across the training targets' range, extended by a quarter of
            that range on each side. Tabulating a row that puts more than 1%
            of its probability outside the native grid warns.
        categorical_features: The categorical columns reach upstream as
            pandas categorical columns whose categories are their codes, so
            upstream orders them as ``categories_`` does.
        device: Where to run: a CPU or one CUDA GPU. Upstream preprocesses
            in float64 on the device, which MPS lacks, so ``"auto"`` runs on
            the CPU there, with a warning, and ``"mps"`` raises ValueError.
        random_state: The ensemble's seed. A group runs on a CPU
            ``torch.Generator`` seeded by its first member,
            ``SeedSequence([random_state, i])``, which draws the members'
            sign flips, column shuffles and category orders, so they are the
            same on every device.
        chunk_size: Query rows per call of upstream's ``predict``. A query's
            answer does not depend on the other queries, beyond float
            rounding (see :doc:`/models/seldon`).
        softmax_temperature: Only ``"auto"``: the quantile head has no
            softmax, so any other value raises ValueError. Recorded in
            ``provenance_`` as None.
        mixed_precision: On CUDA, upstream under float16 autocast, as its
            released configuration runs it; False runs in float32.
        outlier_threshold: lazy's soft clip of the features, before Seldon
            sees them, when a number. ``"auto"`` is no clip of lazy's;
            Seldon's own clip at 4 standard deviations applies anyway.
        progress: A progress bar over the query rows.
        verbose: Print log messages to stdout.

    Attributes:
        grid_: The resolved default output grid.
        native_grid_: The native grid, histogram-normalized: 1,500 bins over
            the training targets' range (all of them, bagged or not) padded
            by a quarter of it on each side; for a constant target, the
            three bins that ``ContextEnsembleEstimator`` gives it.
        checkpoint_: The pinned checkpoint's directory, a
            :class:`pathlib.Path`.
        provenance_: Which weights, code and ensemble answered, as a dict.
        handles_: Per member group, its fitted ``neuralk_oss.SeldonICL`` and
            context.
        n_quantiles_: How many quantiles the backbone returns per row.
        n_context_: Context rows ``fit`` was given.

    Examples:
        >>> est = SeldonQuantile(version="seldon-mini", n_estimators=16)
        >>> est.version, est.n_estimators
        ('seldon-mini', 16)
    """

    backend = "seldon"
    display_name = "Seldon"
    method_note = (
        "Quantiles of Seldon's regression head, trimmed across members and "
        "clamped near the targets' range."
    )
    extra = "seldon"
    upstream_package = "neuralk_oss"
    native_output = "quantiles"
    # Seldon's power, robust and rank transforms are fitted on standardized
    # and clipped columns and are not the uniform transforms of those names.
    native_transforms = {"none": "identity"}
    auto_tokens = _SELDON_RECIPE["transforms"]
    supports_native_bagging = False
    member_combination = "quantile_average"
    kv_cache_modes = (True, False)
    has_softmax = False
    native_outlier_clipping = False
    native_categorical = True
    cpu_friendly_versions = ("seldon-mini",)
    recipes = _RECIPES

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        version: str = "seldon",
        n_estimators: int = 8,
        transforms: str | tuple[str, ...] = "auto",
        feature_shuffle: bool = True,
        max_features: int | float | None = None,
        bag_size: int | float | None = None,
        kv_cache: bool = True,
        y_grid: grid_lib.GridLike = None,
        categorical_features: Any = "from_dtype",
        device: str = "auto",
        random_state: int | None = 0,
        chunk_size: int = 8_192,
        softmax_temperature: float | str = "auto",
        mixed_precision: bool = True,
        outlier_threshold: float | str | None = "auto",
        progress: _progress.Progress = "auto",
        verbose: bool = False,
    ):
        self.version = version
        self.n_estimators = n_estimators
        self.transforms = transforms
        self.feature_shuffle = feature_shuffle
        self.max_features = max_features
        self.bag_size = bag_size
        self.kv_cache = kv_cache
        self.y_grid = y_grid
        self.categorical_features = categorical_features
        self.device = device
        self.random_state = random_state
        self.chunk_size = chunk_size
        self.softmax_temperature = softmax_temperature
        self.mixed_precision = mixed_precision
        self.outlier_threshold = outlier_threshold
        self.progress = progress
        self.verbose = verbose

    def _device_problem(self, device: str) -> str | None:
        if device == "mps":
            return (
                "upstream preprocesses the features in float64 on the "
                "device, and MPS has no float64"
            )
        return None

    def _after_fit(self) -> None:
        self.n_quantiles_ = _N_QUANTILES

    def _fit_group(
        self,
        X: _typing.FloatArray,
        y: _typing.FloatArray,
        group: _members.MemberGroup,
    ) -> _SeldonGroup:
        recipe = self._pinned_recipe(self.version)
        offset, scale = _quantile_head.target_scaling(y)
        low, high = float(np.min(y)), float(np.max(y))
        margin = recipe["clip_margin"]
        handle = _SeldonGroup(
            n_members=group.n_members,
            seed=group.seed,
            transforms=(
                self.auto_tokens
                if group.native_transforms is None
                else _members.cycle_tokens(
                    group.native_transforms,
                    "Seldon cycles its transforms over the members, so it "
                    "cannot run {tokens}",
                )
            ),
            feature_shuffle=(
                recipe["recipe"]["feature_shuffle"]
                if group.feature_shuffle
                else None
            ),
            context=(X, (y - offset) / scale),
            offset=offset,
            scale=scale,
            bounds=(
                (1 + margin) * low - margin * high,
                (1 + margin) * high - margin * low,
            ),
            categorical=self._categorical_columns(group),
        )
        self._fit_estimator(handle)
        return handle

    def _fit_estimator(self, handle: _SeldonGroup) -> None:
        """Fits a group's ``SeldonICL`` on the shared network.

        Upstream's ``SeldonRegressor.fit`` with the pinned settings, on the
        whole context, with the recipe's draws on a CPU generator.

        Args:
            handle: The group, with its context; its estimator is set here.
        """
        neuralk = self._import_backend()
        from neuralk_oss.inference import _inference  # noqa: PLC0415
        import torch  # noqa: PLC0415 - torch comes with the extra.

        recipe = self._pinned_recipe(self.version)
        network = self._network()
        estimator = neuralk.SeldonICL(
            network,
            query_chunk_size=recipe["query_chunk_size"],
            max_cache_gb=recipe["max_cache_gb"] if self.kv_cache_ else 0.0,
        )
        X, target = handle.context
        x = self._table(X, handle.categorical)
        y = self._table(target[:, None], np.zeros(1, dtype=bool))
        with _locks.network_lock(network), self._inference():
            estimator.fit(
                x=x,
                y=y,
                recipe=_seldon_recipe(
                    neuralk,
                    recipe["recipe"],
                    handle.transforms,
                    handle.feature_shuffle,
                ),
                num_estimators=handle.n_members,
                # Upstream's own choice for its "auto"; it changes an answer
                # only by float rounding.
                estimator_batch_size=_inference.member_batch_size(
                    X.shape[0], X.shape[1], handle.n_members
                ),
                generator=torch.Generator().manual_seed(handle.seed),
            )
        handle.estimator = estimator

    def _predict_group(
        self, handle: _SeldonGroup, X: _typing.FloatArray
    ) -> distributions.QuantileDistribution:
        with _locks.network_lock(self._network()), self._inference():
            out = handle.estimator.predict(self._table(X, handle.categorical))
        # Upstream's trimmed mean of the members' sorted quantiles, in the
        # standardized target's units, shape (n_queries, n_quantiles).
        quantiles = out.numerical.cpu().double().numpy()
        if quantiles.shape[1] != self.n_quantiles_:
            raise RuntimeError(
                f"{self.display_name} returned {quantiles.shape[1]} quantiles "
                f"per row, not {self.n_quantiles_}"
            )
        return distributions.QuantileDistribution(
            _quantile_head.quantile_levels(self.n_quantiles_),
            np.clip(
                quantiles * handle.scale + handle.offset,
                *handle.bounds,
                out=quantiles,
            ),
        )

    def _table(
        self, X: _typing.FloatArray, categorical: npt.NDArray[np.bool_]
    ) -> Any:
        """Rows as upstream's ``SeldonRegressor`` hands them to its model.

        An ``sdm.TableTensor`` on ``device_``, made by upstream's own
        conversion from pandas, with each column's type given: numerical
        columns in float32, and categorical ones whose categories are their
        codes, NaN for a missing or unseen category. Upstream aligns the
        categories by value, so every chunk of queries is read alike.

        Args:
            X: The rows, shape (n_rows, n_columns).
            categorical: Which columns are categorical, shape (n_columns,).

        Returns:
            An ``sdm.TableTensor`` of shape (n_rows, n_columns).
        """
        import sdm  # noqa: PLC0415 - neuralk-oss's dependency.

        names = [f"x{column}" for column in range(X.shape[1])]
        frame = pd.DataFrame(
            {
                name: pd.Categorical(X[:, column])
                if is_category
                else X[:, column]
                for column, (name, is_category) in enumerate(
                    zip(names, categorical, strict=True)
                )
            }
        )
        stypes = {
            name: "categorical" if is_category else "numerical"
            for name, is_category in zip(names, categorical, strict=True)
        }
        return sdm.TableTensor.from_pandas(
            df=frame, stypes=stypes, device=_device.indexed(self.device_)
        )

    def _inference(self) -> Any:
        """Upstream's inference context: autocast and attention kernels.

        Float16 autocast on CUDA under ``mixed_precision``, and PyTorch's
        attention kernels but cuDNN's, as the recipe pins.
        """
        from neuralk_oss.inference import _inference  # noqa: PLC0415
        import torch  # noqa: PLC0415 - torch comes with the extra.

        return _inference._inference(  # noqa: SLF001 - upstream's own.
            torch.device(_device.indexed(self.device_)),
            self.mixed_precision_,
            self._pinned_recipe(self.version)["cudnn_attention"],
        )

    def _network_loader(self) -> tuple[str, Callable[..., Any]]:
        """The network's precision and loader; see :meth:`_network`.

        The weights are float32: upstream only autocasts.
        """
        return "float32", _load_network

    def _read_network(
        self, load: Callable[..., Any], checkpoint: pathlib.Path
    ) -> Any:
        """Builds the version's network on ``device_``; see :meth:`_network`."""
        return load(checkpoint, _device.indexed(self.device_))

    def _recipe(self) -> dict[str, Any]:
        recipe = self._pinned_recipe(self.version)
        return {
            **super()._recipe(),
            "seldon": {
                "recipe": {
                    key: list(value) if isinstance(value, tuple) else value
                    for key, value in recipe["recipe"].items()
                },
                "clip_margin": recipe["clip_margin"],
                "autocast": self._autocast(),
                "groups": [handle.provenance() for handle in self.handles_],
            },
        }

    def _autocast(self) -> str | None:
        """The autocast dtype in force, for ``provenance_``; None for none."""
        if not self.mixed_precision_:
            return None
        return self._pinned_recipe(self.version)["autocast"]

    def _pickled_handle(self, handle: _SeldonGroup) -> _SeldonGroup:
        """A group without its estimator, which holds the network.

        The group keeps its context, from which the first prediction fits
        the estimator again (:meth:`_rebuild_caches`).
        """
        return dataclasses.replace(handle, estimator=None)

    def _rebuild_caches(self) -> None:
        """Fits again each group's estimator that a pickle left out.

        The same context and seed give the same estimator as the fit, on
        this model's device.
        """
        for handle in self.handles_:
            if handle.estimator is None:
                self._fit_estimator(handle)

    def _relocated_provenance(self) -> dict[str, Any]:
        return {
            "seldon": {
                **self.provenance_["seldon"],
                "autocast": self._autocast(),
            }
        }


@dataclasses.dataclass(eq=False)
class _SeldonGroup:
    """One member group's fitted estimator and its context.

    Attributes:
        n_members: The members upstream runs for the group.
        seed: The seed of the group's CPU ``torch.Generator``.
        transforms: The transforms upstream's members cycle through.
        feature_shuffle: How upstream permutes the members' columns,
            ``"latin"``, or None for not at all.
        context: The group's prepared context features and standardized
            targets.
        offset: The mean the targets were standardized by.
        scale: Their standard deviation, or 1 for a constant target.
        bounds: The interval the quantiles are clamped to, in the targets'
            units.
        categorical: Which columns of the features are categorical, shape
            (n_columns,).
        estimator: The fitted ``neuralk_oss.SeldonICL``, or None in a
            pickle.
    """

    n_members: int
    seed: int
    transforms: tuple[str, ...]
    feature_shuffle: str | None
    context: tuple[_typing.FloatArray, _typing.FloatArray]
    offset: float
    scale: float
    bounds: tuple[float, float]
    categorical: npt.NDArray[np.bool_]
    estimator: Any = None

    def provenance(self) -> dict[str, Any]:
        """What ran, for ``provenance_``."""
        return {
            "seed": int(self.seed),
            "members": self.n_members,
            "transforms": list(self.transforms),
            "feature_shuffle": self.feature_shuffle,
        }


def _seldon_recipe(
    neuralk: Any,
    settings: Mapping[str, Any],
    transforms: tuple[str, ...],
    feature_shuffle: str | None,
) -> Any:
    """Upstream's recipe for a group, built from the pinned settings.

    Its random steps draw on the generator's device, a CPU one, and move
    to the data's device (:func:`lazy.models._kumo_draws.draw_on_generator`).

    Args:
        neuralk: The ``neuralk_oss`` package.
        settings: The pinned arguments of ``neuralk_oss.SeldonRecipe``.
        transforms: The transforms the group's members cycle through.
        feature_shuffle: How the members' columns are permuted, or None.

    Returns:
        A built ``sdm.processing.Recipe``.
    """
    recipe = neuralk.SeldonRecipe(
        **{
            **settings,
            "transforms": transforms,
            "feature_shuffle": feature_shuffle,
        }
    ).build()
    _kumo_draws.draw_on_generator(recipe)
    return recipe


def _load_network(path: pathlib.Path, device: str) -> Any:
    """Builds the regression network from the pinned snapshot.

    Upstream's own loader, which checks the config against the weights, on
    the pinned snapshot rather than upstream's download.

    Args:
        path: The snapshot's directory, holding ``config.json`` and the
            regressor's ``.safetensors`` file.
        device: Where the weights go.

    Returns:
        The ``neuralk_oss.Seldon`` network, in evaluation mode, on
        ``device``.
    """
    import neuralk_oss  # noqa: PLC0415 - optional extra.

    return neuralk_oss.Seldon.from_pretrained(
        path, task="regression", device=device
    )
