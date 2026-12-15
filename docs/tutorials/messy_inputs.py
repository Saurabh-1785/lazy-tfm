# ---
# jupyter:
#   accelerator: GPU
#   colab:
#     gpuType: T4
#     provenance: []
#   gallery:
#     description: Categorical columns, missing values and column order.
#   jupytext:
#     formats: ipynb,py:percent
#     notebook_metadata_filter: accelerator,colab,gallery
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Messy inputs: categories and missing values
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/biprateep/lazy-tfm/blob/tutorials/messy_inputs.ipynb)
# [![View on GitHub](https://img.shields.io/badge/View%20on-GitHub-181717?logo=github)](https://github.com/biprateep/lazy-tfm/blob/tutorials/messy_inputs.ipynb)
#
# Real tables are rarely a clean block of numbers, as they have categorical
# columns, missing entries and columns in an arbitrary order. In this tutorial,
# we predict the distribution of house sale prices from such a table with its
# categorical columns as they are, measure how the predicted distributions
# degrade as features are removed, and check what `lazy` does when the
# columns are shuffled.

# %% [markdown]
# ## Setup
#
# On Google Colab, the cell below installs the package with the TabPFN backend.
# Elsewhere, install it first with `pip install 'lazy-tfm[tabpfn]'`. On Colab,
# choose *Runtime → Change runtime type → T4 GPU*.

# %%
import sys

if "google.colab" in sys.modules:
    # %pip install -q 'lazy-tfm[tabpfn]'
    pass

# %%
import warnings  # Catching a warning

import matplotlib.pyplot as plt  # Plotting
import numpy as np  # Arrays
import pandas as pd  # Tables
from sklearn import base  # Cloning estimators
from sklearn import model_selection  # Splits and cross-validation

import lazy
from lazy import datasets
from lazy import metrics
from lazy import plotting

SEED = 299792458  # One seed for everything random

plotting.use_style()
plt.rcParams["figure.dpi"] = 110  # Readable in a notebook

# %% [markdown]
# ## The data
#
# We use the Ames housing dataset, which holds 2,930 house sales in Ames, Iowa,
# from 2006 to 2010, each described by 80 features (see
# [Demo datasets](https://lazy-tfm.readthedocs.io/en/latest/guide/datasets.html)).
# `load_dataset` returns the features as a pandas DataFrame as the source gives
# them, so 46 columns keep the `category` dtype. The sale price is in thousands
# of US dollars, and we hold out 930 sales as the test set, which leaves 2,000
# as the context.

# %%
data = datasets.load_dataset("ames_housing")
X, y = data.X, data.y / 1000  # Sale price [thousand USD]

X_train, X_test, y_train, y_test = model_selection.train_test_split(
    X, y, test_size=930, random_state=SEED
)
categorical = X.select_dtypes("category").columns
print(f"{len(X_train):,} context rows, {len(X_test):,} test rows")
print(f"{len(categorical)} categorical columns of {X.shape[1]}")
X_train[categorical[:6]].head()

# %% [markdown]
# ## Categorical columns
#
# Every model in `lazy` takes categorical columns as they are, through its
# `categorical_features` parameter. Its default, `"from_dtype"`, marks the
# columns of pandas' `category` type that are not ordered, which here are
# all 46 of them, so we fit the model on the table as it is.
#
# Each marked column reaches the model as the codes 0 to k - 1 of the k
# categories that the context holds, and a missing value, or a category that
# the context does not hold, becomes `NaN`, a missing value. TabPFN, the
# default model, is told which columns are categorical and encodes them
# itself, as do Kumo Tabular and Causilo, while TabICL, TabFM and LimiX-2 read
# the codes as numbers, in the order of the categories (see
# [Limits](https://lazy-tfm.readthedocs.io/en/latest/guide/limits.html#categorical-columns)).
# A column of pandas' ordered `category` type is not marked by default, and
# its codes reach every model as numbers, in the order of its categories.
# Numeric columns stay numeric unless marked. To mark other columns, we
# would pass their names, positions or a boolean mask, such as
# `categorical_features=[*categorical, "Mo_Sold"]` to read the month of sale
# as a category too; `None` marks none.

# %%
model = lazy.LazyModel(random_state=SEED).fit(X_train, y_train)
neighborhoods = model.categories_[X.columns.get_loc("Neighborhood")]
print(f"{model.is_categorical_.sum()} columns read as categories")
print(f"Neighborhood: {len(neighborhoods)} categories, codes 0 for", end=" ")
print(f"{neighborhoods[0]!r} to {len(neighborhoods) - 1} for", end=" ")
print(f"{neighborhoods[-1]!r}")

# %% [markdown]
# Since the model is a scikit-learn estimator, `cross_val_score` works on it
# and refits the context on each of three folds of the full dataset. The
# score of a `lazy` model is the negative CDE loss, so higher is better (the
# CDE loss can be negative, which makes these scores positive).

# %%
cv = model_selection.KFold(3, shuffle=True, random_state=SEED)
scores = model_selection.cross_val_score(model, X, y, cv=cv)
print("Score per fold:", np.round(scores, 4))

# %% [markdown]
# On the test set, we score the predicted distributions with the continuous
# ranked probability score (CRPS), which is in the units of the target and
# reduces to the absolute error for a point prediction, and compute how often
# the true price falls inside the central 90% interval. We use 400 bins
# between 0 and 800 thousand USD for the CRPS.


# %%
grid = lazy.Grid.from_edges(np.linspace(0, 800, 401), normalization="trapezoid")


def scores_on(
    model: lazy.LazyModel, X: pd.DataFrame, y: np.ndarray
) -> tuple[float, float]:
    """CRPS [thousand USD] and 90% interval coverage of a fitted model."""
    pdfs = model.predict_proba(X, y_grid=grid)
    lo, hi = model.predict_interval(X, 0.9).T
    coverage = float(np.mean((lo <= y) & (y <= hi)))
    return metrics.crps(y, grid, pdfs), coverage


crps_clean, coverage_clean = scores_on(model, X_test, y_test)
print(f"CRPS {crps_clean:.2f} thousand USD, 90% coverage {coverage_clean:.1%}")

# %% [markdown]
# ## Missing values
#
# `lazy` accepts missing values marked with `NaN` in any column. TabPFN and
# LimiX-2 add missing-value indicators, while TabICL and TabFM impute them (see
# [One interface for every model](https://lazy-tfm.readthedocs.io/en/latest/guide/interface.html)).
# Since the Ames table has no missing entries, we remove a random fraction of
# the feature cells, in both numeric and categorical columns, in two ways. In
# the first, we remove them from the test rows only and predict them with the
# same fitted model. In the second, we also remove the same fraction from the
# context and refit, as when the whole table has gaps.


# %%
def mask(
    X: pd.DataFrame, fraction: float, rng: np.random.Generator
) -> pd.DataFrame:
    """X with a random fraction of its cells set to missing."""
    return X.mask(rng.random(X.shape) < fraction)


rng = np.random.default_rng(SEED)
fractions = [0.0, 0.1, 0.25, 0.5]
test_only, both = [], []
for fraction in fractions:
    X_test_masked = mask(X_test, fraction, rng)
    test_only.append(scores_on(model, X_test_masked, y_test))
    refit = base.clone(model).fit(mask(X_train, fraction, rng), y_train)
    both.append(scores_on(refit, X_test_masked, y_test))
test_only, both = np.array(test_only), np.array(both)

# %% tags=["thumbnail"]
percent = 100 * np.array(fractions)
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
for scores, label in [(test_only, "test rows"), (both, "context and test")]:
    axes[0].plot(percent, scores[:, 0], "o-", label=f"missing in {label}")
    axes[1].plot(percent, 100 * scores[:, 1], "o-")
axes[1].axhline(90, color="k", ls="--", lw=1, label="nominal 90%")
axes[0].set_ylabel("CRPS [thousand USD]")
axes[1].set_ylabel("90% interval coverage [%]")
for ax in axes:
    ax.set_xlabel("Missing feature cells [%]")
axes[0].legend()
axes[1].legend()
plt.show()

# %%
print("missing  CRPS (test, both)  coverage (test, both)")
for f, (c1, v1), (c2, v2) in zip(fractions, test_only, both):
    print(f"{f:6.0%}   {c1:6.2f} {c2:6.2f}       {v1:6.1%} {v2:6.1%}")

# %% [markdown]
# The figure shows the CRPS (left) and the coverage of the 90% interval (right)
# against the fraction of removed feature cells, and the table gives the same
# numbers. With no missing values, the CRPS is 8.54 thousand USD, and 92.8% of
# the true prices fall inside the 90% interval. When the cells are missing from
# the test rows only, the CRPS grows to 15.56 thousand USD at 50%, and the
# coverage rises to 99.8%, so the distributions are wider than they need to be.
# When the context has the same gaps, the CRPS grows less (11.48 vs. 15.56
# thousand USD at 50%), and the coverage stays between 91.4% and 92.8%. This
# might be because a context with missing cells shows the model how much the
# price varies when part of a house's description is unknown, which a complete
# context cannot. While we removed the cells at random here, which real gaps
# rarely are, this suggests that a context with the same kind of gaps as the
# rows to be predicted is better than one of complete rows only.

# %% [markdown]
# ## Column names and order
#
# When the features have column names, `fit` records them as
# `feature_names_in_` and checks them at prediction time.

# %%
model.feature_names_in_[:5]

# %% [markdown]
# The same columns in a different order are put back in the order of `fit`
# before the model sees them, so reversing the columns of the test set leaves
# the predictions unchanged. A table without names (here a NumPy array) is
# used by position, with a warning.

# %%
reversed_columns = X_test[X_test.columns[::-1]]
same = np.array_equal(
    model.predict(X_test, method="mode"),
    model.predict(reversed_columns, method="mode"),
)
print("Same predictions with the columns reversed:", same)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    model.predict(X_test.to_numpy(), method="mode")
print(caught[-1].message)

# %% [markdown]
# Besides pandas DataFrames, the features can be NumPy arrays, structured
# arrays or astropy tables (whose masked entries also become `NaN`), and
# anything with a `to_pandas()` method.
#
# For the next steps, we suggest the following pages:
#
# - [One interface for every model](https://lazy-tfm.readthedocs.io/en/latest/guide/interface.html):
#   the input formats and how each model treats missing values.
# - [Limits](https://lazy-tfm.readthedocs.io/en/latest/guide/limits.html):
#   categorical columns and other cases to watch for.
# - [Basic usage](https://lazy-tfm.readthedocs.io/en/latest/tutorials/basic_usage.html):
#   the full workflow, from `fit` to the metrics.
