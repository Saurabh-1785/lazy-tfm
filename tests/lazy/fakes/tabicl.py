# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""TabICLRegressor without a backbone, with upstream's member plan.

The members are planned by upstream's own ``EnsembleGenerator``, which the
backend reads to check that the members it asked for ran, so this fake needs
the tabicl package. The rest follows upstream's contract where the backend
depends on it: the regressor loads its network from ``model_path`` in
``_load_model``, the network keeps the cache of its last call on itself, and
a pickle leaves the network out and reloads it eagerly on unpickling, from
the pickled path and on the pickled device.

It replaces no private lazy name; ``tabicl.TabICLRegressor`` is upstream's.
"""

import pathlib
import types

import numpy as np
import pytest

import fakes
from lazy.models import _hub
from lazy.models import tabicl

LAZY_SEAMS = ()
"""The private lazy names that :func:`install` replaces: none."""

SETTINGS = {"n_estimators": 2}
"""Small enough for the behavioral suite."""

SPREAD = np.linspace(-1.5, 1.5, 9)
"""Where the fake's quantiles sit, in standardized units of the target."""

MEMBER_TILT = 0.2
"""How far a member's order of the columns moves its signal.

A member's signal moves by ``MEMBER_TILT`` times the difference between a
mean of its query row's columns weighted by their place (1 to 2) and their
plain mean, so that members whose columns upstream shuffles otherwise
differ. :meth:`Regressor.predict` adds the members' mean of that term.
"""

N_WEIGHTS = 500_000
"""Float64 weights in the fake network, so that a pickled one shows (4 MB)."""


class _Pool:
    """Upstream's pool of page-locked staging buffers: it counts clears."""

    def __init__(self):
        self.clears = 0

    def clear(self):
        """Drops the buffers, of which the fake has none."""
        self.clears += 1


class _Manager:
    """Upstream's ``InferenceManager``, in small: it turns autograd off."""

    def __init__(self):
        self._buffer_pool = _Pool()

    def configure(self, **_):
        """Takes upstream's settings."""

    def __call__(self, forward_fn, inputs, **_):
        import torch  # noqa: PLC0415 - optional extra.

        with torch.no_grad():
            return forward_fn(**inputs)


def _quantiles(queries, context_mean):
    """The fake's quantiles: :data:`SPREAD` about a signal of each query.

    Args:
        queries: The members' query rows, shape (n_members, n_queries,
            n_features).
        context_mean: Each member's mean context feature, shape
            (n_members,).

    Returns:
        The quantiles, shape (n_members, n_queries, n_quantiles).
    """
    import torch  # noqa: PLC0415 - optional extra.

    signal = torch.tanh(queries.mean(dim=-1) - context_mean[:, None])
    signal = signal + _member_term(queries)
    return signal[..., None] + torch.as_tensor(SPREAD, dtype=queries.dtype)


def _member_term(queries):
    """The move of each member's signal by its order of the columns.

    Args:
        queries: The members' query rows, a torch tensor of shape
            (n_members, n_queries, n_features).

    Returns:
        :data:`MEMBER_TILT` times the place-weighted mean of each row less
        its mean, shape (n_members, n_queries).
    """
    import torch  # noqa: PLC0415 - optional extra.

    place = torch.linspace(1.0, 2.0, queries.shape[-1], dtype=queries.dtype)
    place = place / place.mean()
    return MEMBER_TILT * ((queries * place).mean(dim=-1) - queries.mean(dim=-1))


class Network:
    """Stands in for upstream's ``TabICL`` network.

    Like upstream's, it keeps the cache of its last call on itself
    (``_cache``) until ``clear_cache``, and its cached forward runs each
    module through a manager that turns autograd off.
    """

    def __init__(self):
        self._cache = None
        # Upstream's is a module, in evaluation mode once loaded.
        self.training = False
        self.col_embedder = types.SimpleNamespace(inference_mgr=_Manager())
        self.row_interactor = types.SimpleNamespace(inference_mgr=_Manager())
        self.icl_predictor = types.SimpleNamespace(inference_mgr=_Manager())
        self.weights = np.zeros(N_WEIGHTS)
        self.num_quantiles = SPREAD.size
        # Upstream's is a module that makes the quantiles monotone; the
        # fake's already are.
        self.quantile_dist = lambda raw: types.SimpleNamespace(quantiles=raw)

    def to(self, device):
        del device  # Unused: it stays where it is.
        return self

    def clear_cache(self):
        self._cache = None

    def requires_grad_(self, requires_grad=True):
        """The fake has no weights to freeze."""
        del requires_grad  # Unused: no weights.
        return self

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def _train_forward(self, X, y_train):
        """Raw quantiles on torch's graph, from upstream's member views.

        Args:
            X: The members' context and query rows, shape (n_members,
                n_rows, n_features).
            y_train: The members' context targets, shape (n_members,
                n_context).

        Returns:
            Quantiles at :data:`SPREAD` about a signal of each query, shape
            (n_members, n_queries, n_quantiles).
        """
        assert self.training
        n_context = y_train.shape[1]
        return _quantiles(X[:, n_context:], X[:, :n_context].mean(dim=(1, 2)))

    def forward_with_cache(
        self,
        X_train=None,
        y_train=None,
        X_test=None,
        use_cache=False,
        store_cache=True,
        cache_mode="kv",
    ):
        """Upstream's cached forward, in small: what _train_forward gives.

        ``store_cache=True`` keeps the context rows' mean; ``use_cache=True``
        reads the query rows against it, through the predictor's manager.
        """
        assert not self.training and cache_mode == "kv"
        if use_cache == store_cache:
            raise ValueError("Exactly one of use_cache or store_cache")
        if store_cache:
            self._cache = X_train.mean(dim=(1, 2))
            return None
        return self.icl_predictor.inference_mgr(
            _quantiles, inputs={"queries": X_test, "context_mean": self._cache}
        )

    def modules(self):
        """Upstream's modules that run through a manager."""
        return [self.col_embedder, self.row_interactor, self.icl_predictor]

    def parameters(self):
        """Upstream's weights on the device: the fake's are not torch's."""
        return []

    def buffers(self):
        """Upstream's other tensors on the device: none."""
        return []

    def cached_context(self):
        """The context a cached call answers from: the network's own."""
        return self._cache


class Regressor:
    """Stands in for ``tabicl.TabICLRegressor``."""

    recorder = None
    """Set by :func:`install`."""

    from_views = False
    """Set by :func:`install`: whether ``predict`` reads the member views."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.random_state = kwargs["random_state"]
        self.model_path = kwargs["model_path"]
        self.device = kwargs["device"]
        self.use_amp = kwargs["use_amp"]
        self.kv_cache = kwargs["kv_cache"]
        self.batch_size = kwargs["batch_size"]
        self.offload_mode = kwargs["offload_mode"]
        self.inference_config = kwargs["inference_config"]

    def set_params(self, **params):
        """As scikit-learn's: sets the arguments, and records them."""
        self.kwargs.update(params)
        for name, value in params.items():
            setattr(self, name, value)
        return self

    def _resolve_device(self):
        self.device_ = str(self.device)

    def _build_inference_config(self):
        self.inference_config_ = {"device": self.device_, "amp": self.use_amp}

    def _move_cache_to_device(self):
        """Nothing to move: the fake's cache is a NumPy array."""

    def _load_model(self):
        """Loads the network from ``model_path``, which must exist.

        A checkpoint exists only where the hub puts it now.

        Raises:
            ValueError: If ``model_path`` is not there.
        """
        found = _hub.get_checkpoint("tabicl", "v2").download()
        if pathlib.Path(self.model_path) != found:
            raise ValueError(f"Checkpoint not found at '{self.model_path}'")
        self.recorder.loads.append(self.device)
        self.model_ = Network()
        # Upstream's configuration, as far as lazy reads it.
        self.model_config_ = {
            "embed_dim": 8,
            "row_num_cls": 4,
            "col_num_blocks": 3,
            "col_num_inds": 16,
            "icl_num_blocks": 2,
        }
        self.model_path_ = found

    def fit(self, X, y):
        from tabicl._sklearn import preprocessing  # noqa: PLC0415

        self.recorder.add(
            self.random_state, rows=fakes.row_ids(X), y=np.array(y)
        )
        self._resolve_device()
        self._build_inference_config()
        self._load_model()
        self.model_.to(self.device_)
        # Upstream's encoder, which also fills missing values, comes first.
        self.X_encoder_ = preprocessing.TransformToNumerical()
        X = self.X_encoder_.fit_transform(X)
        self.context_ = np.array(X, dtype=np.float64)
        self.n_samples_in_, self.n_features_in_ = self.context_.shape
        self.ensemble_generator_ = preprocessing.EnsembleGenerator(
            classification=False,
            n_estimators=self.kwargs["n_estimators"],
            norm_methods=self.kwargs["norm_methods"],
            feat_shuffle_method=self.kwargs["feat_shuffle_method"],
            outlier_threshold=self.kwargs["outlier_threshold"],
            random_state=self.random_state,
        ).fit(X, y)
        self.model_kv_cache_ = None
        if self.kv_cache:
            self._build_kv_cache()
        return self

    def _build_kv_cache(self):
        """Records the cache from the context, as upstream's fit does."""
        # Upstream records the cache on the network, then takes it.
        self.model_._cache = self.context_
        self.model_kv_cache_ = self.model_.cached_context()
        self.model_.clear_cache()

    def predict(self, X, output_type):
        del output_type  # Unused: always the raw quantiles.
        if self.from_views:
            return _predicted_from_views(self, X)
        if self.model_kv_cache_ is None:
            context = self.context_
        else:
            # Upstream hands the network the cache and leaves it there.
            self.model_._cache = self.model_kv_cache_
            context = self.model_.cached_context()
        signal = fakes.response(self.X_encoder_.transform(X), context)
        signal = signal + _members_term(self, X)
        return (signal[:, None] + SPREAD).astype(np.float32)

    def __getstate__(self):
        state = dict(self.__dict__)
        for name in (
            "model_",
            "model_config_",
            "model_path_",
            "device_",
            "inference_config_",
        ):
            state.pop(name, None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "context_" in state:  # Fitted: upstream reloads at once.
            self._resolve_device()
            self._load_model()
            self.model_.to(self.device_)
            self._build_inference_config()
            self._move_cache_to_device()


def _members_term(regressor, X):
    """The members' mean of :func:`_member_term`, on upstream's views.

    Args:
        regressor: The fitted fake.
        X: Query features, shape (n_queries, n_features).

    Returns:
        The mean move, float64, shape (n_queries,).
    """
    import torch  # noqa: PLC0415 - optional extra.

    views = regressor.ensemble_generator_.transform(
        regressor.X_encoder_.transform(X), mode="both"
    )
    members = torch.as_tensor(
        np.concatenate([view[0] for view in views.values()]),
        dtype=torch.float64,
    )
    term = _member_term(members[:, len(regressor.context_) :])
    return term.mean(dim=0).numpy()


def _predicted_from_views(regressor, X):
    """The network's quantiles on upstream's member views, averaged.

    What the differentiable pass's training forward gives, as upstream's
    ``predict`` runs its network on the views of its preprocessing.

    Args:
        regressor: The fitted fake.
        X: Query features, shape (n_queries, n_features).

    Returns:
        The members' average quantiles, float32, shape (n_queries,
        n_quantiles).
    """
    import torch  # noqa: PLC0415 - optional extra.

    views = regressor.ensemble_generator_.transform(
        regressor.X_encoder_.transform(X), mode="both"
    )
    members = torch.as_tensor(
        np.concatenate([view[0] for view in views.values()]),
        dtype=torch.float32,
    )
    n_context = len(regressor.context_)
    quantiles = _quantiles(
        members[:, n_context:], members[:, :n_context].mean(dim=(1, 2))
    )
    return quantiles.mean(dim=0).numpy()


def install(monkeypatch, recorder, *, from_views=False):
    """Installs the fake; see the module docstring.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        recorder: Records each regressor's rows and targets, and each
            network load's device.
        from_views: Whether ``predict`` runs the network on upstream's
            member views, as the differentiable pass does, rather than on
            the raw features.

    Returns:
        :class:`lazy.models.tabicl.TabICLQuantile`.
    """
    upstream = pytest.importorskip("tabicl")
    pytest.importorskip("tabicl._sklearn.preprocessing")
    monkeypatch.setattr(Regressor, "recorder", recorder)
    monkeypatch.setattr(Regressor, "from_views", from_views)
    monkeypatch.setattr(upstream, "TabICLRegressor", Regressor)
    return tabicl.TabICLQuantile
