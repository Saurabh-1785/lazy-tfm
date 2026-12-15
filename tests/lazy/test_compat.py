# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The patches that let upstream packages run on newer dependencies."""

import importlib
import importlib.machinery
import inspect
import sys
import types

import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
from sklearn import preprocessing
from sklearn import utils as sklearn_utils

from lazy import _compat


def _earlier_dense_fit(self, X, random_state):
    """LimiX's QTx override, in the signature before scikit-learn 1.10."""
    preprocessing.QuantileTransformer._dense_fit(self, X, random_state)


def _current_dense_fit(self, X, random_state, sample_weight=None):
    """An override that already takes sample_weight."""
    del self, X, random_state, sample_weight


def _upstream():
    """A module of upstream code with fresh quantile transformer subclasses."""
    base = preprocessing.QuantileTransformer
    module = types.ModuleType("upstream")
    module.Earlier = type(
        "Earlier", (base,), {"_dense_fit": _earlier_dense_fit}
    )
    module.Current = type(
        "Current", (base,), {"_dense_fit": _current_dense_fit}
    )
    module.Inherits = type("Inherits", (base,), {})
    module.Linear = type("Linear", (base,), {})
    module.not_a_class = 3
    return module


def test_is_pandas_df_is_restored_where_scikit_learn_removed_it(monkeypatch):
    dataframe = pytest.importorskip("sklearn.utils._dataframe")
    monkeypatch.delattr(dataframe, "is_pandas_df", raising=False)
    _compat.apply()
    assert dataframe.is_pandas_df(pd.DataFrame({"a": [1.0]}))
    assert not dataframe.is_pandas_df(pd.Series([1.0]))
    assert not dataframe.is_pandas_df(np.ones((2, 2)))


def test_a_present_is_pandas_df_is_left_as_it_is(monkeypatch):
    dataframe = pytest.importorskip("sklearn.utils._dataframe")
    own = object()
    monkeypatch.setattr(dataframe, "is_pandas_df", own, raising=False)
    _compat.apply()
    assert dataframe.is_pandas_df is own


def test_only_a_dense_fit_without_sample_weight_is_patched():
    module = _upstream()
    _compat.patch_quantile_transformers(module)
    patched = vars(module.Earlier)["_dense_fit"]
    assert patched is not _earlier_dense_fit
    assert "sample_weight" in inspect.signature(patched).parameters
    assert vars(module.Current)["_dense_fit"] is _current_dense_fit
    assert "_dense_fit" not in vars(module.Inherits)
    _compat.patch_quantile_transformers(module)
    assert vars(module.Earlier)["_dense_fit"] is patched


def test_a_patched_transformer_transforms_as_scikit_learns_own():
    module = _upstream()
    _compat.patch_quantile_transformers(module)
    rng = np.random.default_rng(0)
    X = rng.lognormal(size=(300, 3))
    X_new = rng.lognormal(size=(50, 3))
    options = {"n_quantiles": 100, "output_distribution": "normal"}
    np.testing.assert_array_equal(
        module.Earlier(**options).fit(X).transform(X_new),
        preprocessing.QuantileTransformer(**options).fit(X).transform(X_new),
    )


def test_a_patched_transformer_refuses_a_sample_weight():
    module = _upstream()
    _compat.patch_quantile_transformers(module)
    X = np.ones((10, 2))
    with pytest.raises(NotImplementedError, match="Earlier does not take"):
        module.Earlier()._dense_fit(X, None, sample_weight=np.ones(10))


def _skewed(n_rows=200, seed=0):
    """Skewed columns with ties and missing values, shape (n_rows, 3)."""
    rng = np.random.default_rng(seed)
    X = rng.lognormal(size=(n_rows, 3))
    X[:, 1] = np.round(X[:, 1])
    X[rng.random(X.shape) < 0.1] = np.nan
    return X


def _percents(n_quantiles):
    """The percentiles scikit-learn fits, as it computes them."""
    return np.linspace(0, 1, n_quantiles) * 100


@pytest.mark.parametrize("method", ["linear", "averaged_inverted_cdf"])
def test_lazys_quantile_transformer_fits_quantiles_by_its_method(method):
    X = _skewed()
    fitted = _compat.QuantileTransformer(method=method, n_quantiles=37).fit(X)
    np.testing.assert_array_equal(
        fitted.quantiles_,
        np.nanpercentile(X, _percents(37), axis=0, method=method),
    )


def test_lazys_quantile_transformer_caps_the_quantiles_at_the_rows():
    X = _skewed(n_rows=20)
    fitted = _compat.QuantileTransformer(n_quantiles=1000).fit(X)
    assert fitted.n_quantiles_ == 20
    assert fitted.quantiles_.shape == (20, 3)


def test_lazys_quantile_transformer_subsamples_without_replacement():
    X = _skewed(n_rows=500)
    fitted = _compat.QuantileTransformer(
        n_quantiles=50, subsample=100, random_state=3
    ).fit(X)
    rows = sklearn_utils.resample(
        X, replace=False, n_samples=100, random_state=np.random.RandomState(3)
    )
    np.testing.assert_array_equal(
        fitted.quantiles_,
        np.nanpercentile(rows, _percents(50), axis=0),
    )


def test_lazys_quantile_transformer_is_scikit_learns_before_1_10():
    if not _compat._fits_quantiles_by("linear"):
        pytest.skip("this scikit-learn fits quantiles by another method")
    X, X_new = _skewed(), _skewed(n_rows=50, seed=1)
    options = {
        "n_quantiles": 100,
        "output_distribution": "normal",
        "subsample": 150,
        "random_state": 0,
    }
    np.testing.assert_array_equal(
        _compat.QuantileTransformer(**options).fit(X).transform(X_new),
        preprocessing.QuantileTransformer(**options).fit(X).transform(X_new),
    )


def test_lazys_quantile_transformer_clones_with_its_method():
    original = _compat.QuantileTransformer(
        method="averaged_inverted_cdf", copy=False
    )
    cloned = sklearn_base.clone(original)
    assert cloned.method == "averaged_inverted_cdf"
    assert cloned.copy is False


@pytest.mark.parametrize("method", ["linear", "averaged_inverted_cdf"])
def test_an_upstream_subclass_takes_the_method_it_is_given(method):
    module = _upstream()
    _compat.use_quantile_method(module.Inherits, method)
    X = _skewed()
    np.testing.assert_array_equal(
        module.Inherits(n_quantiles=37).fit(X).quantiles_,
        np.nanpercentile(X, _percents(37), axis=0, method=method),
    )


def test_an_upstream_subclass_with_its_own_fit_is_left_as_it_is():
    module = _upstream()
    for method in ("linear", "averaged_inverted_cdf"):
        _compat.use_quantile_method(module.Earlier, method)
        assert vars(module.Earlier)["_dense_fit"] is _earlier_dense_fit


def _package(monkeypatch, root, name="upstream"):
    """A package at ``root`` with a submodule ``utils`` loaded from it."""
    package = types.ModuleType(name)
    package.__path__ = [str(root)]
    child = types.ModuleType(f"{name}.utils")
    child.__spec__ = importlib.machinery.ModuleSpec(
        f"{name}.utils", None, origin=str(root / "utils.py")
    )
    monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, f"{name}.utils", child)
    return package, child


def test_a_submodule_left_unbound_by_a_failed_import_is_bound(
    monkeypatch, tmp_path
):
    package, child = _package(monkeypatch, tmp_path)
    _compat.bind_submodules(package)
    assert package.utils is child


def test_a_bound_attribute_is_left_as_it_is(monkeypatch, tmp_path):
    package, _ = _package(monkeypatch, tmp_path)
    package.utils = own = object()
    _compat.bind_submodules(package)
    assert package.utils is own


def test_a_module_in_a_packages_place_gets_none_of_its_submodules(
    monkeypatch, tmp_path
):
    _package(monkeypatch, tmp_path)
    impostor = types.ModuleType("upstream")
    monkeypatch.setitem(sys.modules, "upstream", impostor)
    _compat.bind_submodules(impostor)
    assert not hasattr(impostor, "utils")
    elsewhere = types.ModuleType("upstream")
    elsewhere.__path__ = [str(tmp_path / "other")]
    monkeypatch.setitem(sys.modules, "upstream", elsewhere)
    _compat.bind_submodules(elsewhere)
    assert not hasattr(elsewhere, "utils")


def test_tabpfns_quantile_step_fits_its_models_method():
    pytest.importorskip("tabpfn")
    from lazy.models import tabpfn  # noqa: PLC0415 - needs the extra.

    tabpfn.TabPFNBarDistribution()._import_backend()
    steps = importlib.import_module(
        "tabpfn.preprocessing.steps.adaptive_quantile_transformer"
    )
    X = _skewed()
    fitted = steps.AdaptiveQuantileTransformer(n_quantiles=37).fit(X)
    np.testing.assert_array_equal(
        fitted.quantiles_,
        np.nanpercentile(X, fitted.references_ * 100, axis=0, method="linear"),
    )


def test_an_upstream_subclass_refuses_a_second_method():
    # Only the method the installed scikit-learn lacks is patched in.
    module = _upstream()
    pairs = [
        (module.Inherits, "averaged_inverted_cdf", "linear"),
        (module.Linear, "linear", "averaged_inverted_cdf"),
    ]
    patched = 0
    for cls, method, other in pairs:
        _compat.use_quantile_method(cls, method)
        if "_dense_fit" in vars(cls):
            patched += 1
            _compat.use_quantile_method(cls, method)
            with pytest.raises(ValueError, match="already fits"):
                _compat.use_quantile_method(cls, other)
    assert patched == 1


def test_lazys_quantile_transformer_refuses_a_sparse_matrix():
    sparse = pytest.importorskip("scipy.sparse")
    with pytest.raises(NotImplementedError, match="dense input only"):
        _compat.QuantileTransformer(n_quantiles=3).fit(
            sparse.csr_matrix(np.eye(4))
        )
