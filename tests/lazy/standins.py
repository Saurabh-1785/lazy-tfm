# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Backend-free stand-ins that implement the per-backend interface.

Each member is a k-nearest-neighbour model on its own rows, columns and
transform, so every piece of the shared layer -- planning, scaffolded
transforms, bagging, combination, chunking, native grids -- runs on CPU in
milliseconds with nothing downloaded. Not photo-z methods.

Every stand-in also classifies, as a backend with a class head does: each
member counts its neighbours' classes. Like a network, it favours the
classes in the first positions a little, so a member's class permutation
(``class_shuffle``) changes its answer.
"""

import math
import types

import numpy as np

from lazy import base
from lazy import distributions
from lazy import grid as grid_lib
from lazy.models import _differentiable
from lazy.models import _ensemble
from lazy.models import _hub


def _power(features):
    """A cheap stand-in for a model's own power transform."""
    return np.sign(features) * np.log1p(np.abs(features))


class _KNNStandIn(_ensemble.ContextEnsembleEstimator):
    """The machinery both stand-ins share."""

    display_name = "StandIn"
    extra = "none"
    cpu_friendly = True  # Milliseconds anywhere; never the CPU warning.
    native_categorical = False

    def __init__(
        self,
        *,
        version="v0",
        n_estimators=8,
        transforms="auto",
        feature_shuffle=True,
        max_features=None,
        bag_size=None,
        kv_cache=True,
        y_grid=None,
        categorical_features="from_dtype",
        device="auto",
        random_state=0,
        chunk_size=8_192,
        softmax_temperature="auto",
        mixed_precision=True,
        outlier_threshold="auto",
        progress="auto",
        verbose=False,
        task="auto",
        class_shuffle=True,
        class_prior="context",
        class_extension="auto",
        n_neighbors=12,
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
        self.task = task
        self.class_shuffle = class_shuffle
        self.class_prior = class_prior
        self.class_extension = class_extension
        self.n_neighbors = n_neighbors

    def _import_backend(self):
        return types.ModuleType("standin")

    def _load_checkpoint(self):
        self.checkpoint_ = None
        self.provenance_ = dict.fromkeys(_hub.PROVENANCE_KEYS) | {
            "backend": "standin",
            "version": self.version,
            "device": self.device_,
        }

    def _members(self, X, y, group):
        """Each member's rows, columns and transform, as the model would."""
        rng = np.random.default_rng(group.seed)
        members = []
        for j in range(group.n_members):
            rows = (
                np.arange(len(X))
                if group.member_rows is None
                else group.member_rows[j]
            )
            columns = (
                rng.permutation(X.shape[1])
                if group.feature_shuffle
                else np.arange(X.shape[1])
            )
            tokens = group.native_transforms or self.auto_tokens
            token = tokens[j % len(tokens)]
            members.append((X[rows][:, columns], y[rows], columns, token))
        return members

    max_classes = {"v0": 12}
    # The bias towards the first positions, in nats per position.
    position_bias = 0.2

    def _fit_class_group(self, X, y, group):
        n_classes = self._group_n_classes()
        rng = np.random.default_rng(group.seed)
        members = []
        for member in self._members(X, y, group):
            # The position each class takes in this member, as the model's
            # own class shuffle permutes them.
            positions = (
                rng.permutation(n_classes)
                if self.class_shuffle
                else np.arange(n_classes)
            )
            members.append((member, positions))
        return {"members": members}

    def _predict_class_group(self, handle, X):
        n_classes = self._group_n_classes()
        log_probabilities = []
        for member, positions in handle["members"]:
            neighbours = self._neighbours(member, X).astype(np.intp)
            counts = np.stack(
                [np.bincount(row, minlength=n_classes) for row in neighbours]
            )
            # A class absent from the member's rows has no probability.
            present = np.isin(np.arange(n_classes), member[1])
            with np.errstate(divide="ignore"):
                logits = np.where(
                    present,
                    np.log(counts + 0.5) - self.position_bias * positions,
                    -np.inf,
                )
            log_probabilities.append(
                logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
            )
        return np.logaddexp.reduce(log_probabilities, axis=0) - np.log(
            len(log_probabilities)
        )

    def _neighbours(self, member, X):
        """The redshifts of each query's nearest context rows."""
        context, redshifts, columns, token = member
        query = X[:, columns]
        if token == "power":
            context, query = _power(context), _power(query)
        context = np.nan_to_num(context)
        query = np.nan_to_num(query)
        distance = ((query[:, None, :] - context[None, :, :]) ** 2).sum(-1)
        k = min(self.n_neighbors, len(redshifts))
        return redshifts[np.argsort(distance, axis=1)[:, :k]]


class HistogramStandIn(_KNNStandIn):
    """A bar-distribution stand-in with native transforms and bagging."""

    native_output = "histogram"
    native_transforms = {"none": "none", "power": "power"}
    auto_tokens = ("none", "power")
    supports_native_bagging = True

    def _fit_group(self, X, y, group):
        # Buckets placed by the group's own targets, as bar models do.
        # One row has no spread; any width then gives valid borders.
        borders = y.mean() + (y.std() or 1.0) * np.linspace(-4.0, 4.0, 65)
        self.borders_ = borders
        return {"members": self._members(X, y, group), "borders": borders}

    def _predict_group(self, handle, X):
        borders = handle["borders"]
        masses = np.zeros((len(X), borders.size - 1))
        for member in handle["members"]:
            neighbours = self._neighbours(member, X)
            for row, values in enumerate(neighbours):
                counts, _ = np.histogram(values, bins=borders)
                masses[row] += counts + 1e-3
        return distributions.HistogramDistribution(borders, masses)

    def _native_grid(self):
        return grid_lib.Grid.from_edges(
            self.handles_[0]["borders"], normalization="histogram"
        )

    def _progress_postfix(self, dist):
        return {"buckets": len(dist.bins) - 1}


class ScaffoldedHistogramStandIn(HistogramStandIn):
    """The same, without native bagging: bags become one group per member."""

    supports_native_bagging = False


class QuantileStandIn(_KNNStandIn):
    """A quantile stand-in with one native transform and no bagging."""

    native_output = "quantiles"
    native_transforms = {"none": "none"}
    auto_tokens = ("none",)
    member_combination = "quantile_average"
    levels = np.linspace(0.05, 0.95, 19)

    def _fit_group(self, X, y, group):
        self.support_ = (float(y.min()), float(y.max()))
        return {"members": self._members(X, y, group)}

    def _predict_group(self, handle, X):
        locs = np.mean(
            [
                np.quantile(self._neighbours(m, X), self.levels, axis=1).T
                for m in handle["members"]
            ],
            axis=0,
        )
        return distributions.QuantileDistribution(self.levels, locs)

    def _native_grid(self):
        low, high = self.support_
        pad = 0.02 * ((high - low) or 1.0)  # One row has no spread.
        return grid_lib.Grid.linear(
            low - pad, high + pad, 100, normalization="histogram"
        )

    def _progress_postfix(self, dist):
        return {"quantiles": dist.locs.shape[1]}


class TrimmedQuantileStandIn(QuantileStandIn):
    """The same, its members combined by a trimmed average, as Kumo's are."""

    member_combination = "quantile_trimmed_average"

    def _member_trim_fraction(self):
        return 0.2

    def _predict_members(self, handle, X):
        return [
            distributions.QuantileDistribution(
                self.levels,
                np.quantile(self._neighbours(m, X), self.levels, axis=1).T,
            )
            for m in handle["members"]
        ]

    def _predict_group(self, handle, X):
        return distributions.QuantileDistribution.trimmed_average(
            self._predict_members(handle, X), self._member_trim_fraction()
        )


class SoftKNNStandIn(HistogramStandIn):
    """Soft RBF-attention stand-in with a differentiable class pass."""

    auto_tokens = ("none",)
    differentiable_missing = True
    temperature = 1.0

    def _differentiates_own_recipe(self):
        return True

    def _predict_class_group(self, handle, X):
        n_classes = self._group_n_classes()
        log_probabilities = []
        for member, positions in handle["members"]:
            context, y_m, columns, token = member
            c = np.nan_to_num(context)
            q = np.nan_to_num(X[:, columns])
            if token == "power":
                c, q = _power(c), _power(q)
            dist2 = ((q[:, None, :] - c[None, :, :]) ** 2).sum(-1)
            attn = -dist2 / float(self.temperature)
            attn = attn - np.max(attn, axis=1, keepdims=True)
            exp_attn = np.exp(attn)
            weights = exp_attn / np.sum(exp_attn, axis=1, keepdims=True)
            one_hot = (y_m[:, None] == np.arange(n_classes)[None, :]).astype(
                np.float64
            )
            counts = weights @ one_hot
            present = np.isin(np.arange(n_classes), y_m)
            with np.errstate(divide="ignore"):
                logits = np.where(
                    present,
                    np.log(counts + 0.05) - self.position_bias * positions,
                    -np.inf,
                )
            log_probabilities.append(
                logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
            )
        return np.logaddexp.reduce(log_probabilities, axis=0) - np.log(
            len(log_probabilities)
        )

    def _forward_class_group(
        self,
        handle,
        X,
        y,
        query,
        group,
        *,
        context_moves=False,
        members=None,
    ):
        del context_moves
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        n_classes = self._group_n_classes()
        indices = range(len(handle["members"])) if members is None else members
        parts = []
        for idx in indices:
            member, positions = handle["members"][idx]
            _, _, columns, token = member
            rows = (
                slice(None)
                if group.member_rows is None
                else group.member_rows[idx]
            )
            c = torch.nan_to_num(
                X[rows][:, columns].to(dtype=torch.float64), nan=0.0
            )
            q = torch.nan_to_num(
                query[:, columns].to(dtype=torch.float64), nan=0.0
            )
            if token == "power":
                c = torch.sign(c) * torch.log1p(torch.abs(c))
                q = torch.sign(q) * torch.log1p(torch.abs(q))
            dist2 = ((q[:, None, :] - c[None, :, :]) ** 2).sum(-1)
            weights = torch.softmax(-dist2 / float(self.temperature), dim=1)
            y_m = y[rows]
            one_hot = torch.as_tensor(
                (y_m[:, None] == np.arange(n_classes)[None, :]).astype(
                    np.float64
                ),
                dtype=torch.float64,
                device=weights.device,
            )
            counts = weights @ one_hot
            present = torch.as_tensor(
                np.isin(np.arange(n_classes), y_m),
                dtype=torch.bool,
                device=weights.device,
            )
            bias = torch.as_tensor(
                self.position_bias * positions,
                dtype=torch.float64,
                device=weights.device,
            )
            logits = torch.where(
                present, torch.log(counts + 0.05) - bias, -math.inf
            )
            parts.append(
                _differentiable.TorchCategorical(logits, ordered=self.ordered_)
            )
        return _differentiable.TorchCategorical.mixture(
            parts, ordered=self.ordered_
        )


STANDINS = (
    HistogramStandIn,
    ScaffoldedHistogramStandIn,
    QuantileStandIn,
    TrimmedQuantileStandIn,
)


class GaussianDummy(base.BaseDensityRegressor):
    """p(z | x) = N(x's first column + offset, sigma). Not a photo-z method."""

    def __init__(self, *, sigma=0.1, y_grid=None):
        self.sigma = sigma
        self.y_grid = y_grid

    def _fit(self, X, y):
        self.offset_ = float(np.mean(y) - np.mean(X.iloc[:, 0]))

    def _predict_pdf(self, X, grid):
        centers = np.asarray(X.iloc[:, 0], dtype=float) + self.offset_
        return np.exp(
            -0.5
            * ((grid.centers[None, :] - centers[:, None]) / self.sigma) ** 2
        )


def refuse_every_row(self, X):
    """A ``_predict_distribution`` that fails: no caller may need all rows."""
    raise AssertionError("every row's distributions built at once")
