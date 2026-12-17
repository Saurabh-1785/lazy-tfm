# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
r"""Native categorical columns against their codes read as numbers.

For each dataset with an unordered categorical column, fits one backend
twice on the same rows: "codes" gives the model each category's integer
code with ``categorical_features=None``, and "native" keeps the category
type, which the default ``"from_dtype"`` marks. Text and image columns are
dropped, and dates become days since 1970. Each fit takes ``--n-train``
rows of the training part and scores ``--n-test`` rows of the test part:
MulTaBench's own split (fold 0), or a seeded 70/30 split for the others.

Run it from the repository root, with the backend's extra and pyarrow::

    uv run --extra tabpfn --extra multabench \
        python benchmarks/categorical.py --backend tabpfn --out tabpfn.csv

It prints the setup first, then appends one row per dataset and arm to
``--out``, in the columns ``dataset``, ``backend``, ``version``, ``arm``,
``n_categorical`` (the unordered categorical columns), ``n_features``,
``crps``, ``cde_loss``, ``nll``, ``rmse`` (of the mean) and ``seconds`` (to
fit and score). It refuses to append to a file with other columns.
"""

import argparse
import pathlib
import time

import _common
import numpy as np
import pandas as pd

import lazy
from lazy import _multabench
from lazy import datasets

DATASETS = (
    "insurance",
    "ames_housing",
    "bike_sharing",
    "kings_county",
    "wine_quality",
    *(
        f"multabench_{name}"
        for name in sorted(_multabench.DATASETS)
        if _multabench.DATASETS[name].task == "regression"
    ),
)
"""lazy's datasets with categorical columns. diamonds is left out: its
categorical columns are ordered, so every arm reads them as codes."""


def _codes(X: pd.DataFrame) -> pd.DataFrame:
    """Each categorical column as its integer codes, missing as NaN."""
    X = X.copy()
    for column in X:
        if isinstance(X[column].dtype, pd.CategoricalDtype):
            codes = X[column].cat.codes.astype(float)
            X[column] = codes.where(X[column].notna())
    return X


def _parts(name: str, data_home: str | None) -> tuple:
    """The training and test features and targets of one dataset."""
    if name.startswith("multabench_"):
        train, test = datasets.load_dataset(
            name, split=True, data_home=data_home, images=False
        )
        return (
            _common.tabular(train.X, train.modalities),
            train.y,
            _common.tabular(test.X, test.modalities),
            test.y,
        )
    dataset = datasets.load_dataset(name, data_home=data_home)
    X = _common.tabular(pd.DataFrame(dataset.X), dataset.modalities)
    rows = np.random.default_rng(42).permutation(len(X))
    cut = int(0.7 * len(X))
    y = np.asarray(dataset.y)
    return X.iloc[rows[:cut]], y[rows[:cut]], X.iloc[rows[cut:]], y[rows[cut:]]


def main() -> None:
    """Runs every dataset and arm, appending a row to ``--out`` for each."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backend", required=True)
    parser.add_argument("--version", default=None)
    parser.add_argument("--n-train", type=int, default=512)
    parser.add_argument("--n-test", type=int, default=256)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--data-home", default=None)
    parser.add_argument("datasets", nargs="*", default=DATASETS)
    args = parser.parse_args()
    print(_common.setup(args.backend), flush=True)
    params = {"random_state": 0}
    if args.version:
        params["version"] = args.version
    for name in args.datasets:
        X_train, y_train, X_test, y_test = _parts(name, args.data_home)
        X_train, y_train = _common.sample(X_train, y_train, args.n_train, 0)
        X_test, y_test = _common.sample(X_test, y_test, args.n_test, 1)
        unordered = [
            column
            for column in X_train
            if isinstance(X_train[column].dtype, pd.CategoricalDtype)
            and not X_train[column].dtype.ordered
        ]
        if not unordered:
            continue
        for arm in ("codes", "native"):
            fit_X, test_X = (
                (_codes(X_train), _codes(X_test))
                if arm == "codes"
                else (X_train, X_test)
            )
            extra = {"categorical_features": None} if arm == "codes" else {}
            start = time.perf_counter()
            model = lazy.LazyModel(args.backend, **params, **extra)
            model.fit(fit_X, y_train)
            row = {
                "dataset": name,
                "backend": args.backend,
                "version": args.version,
                "arm": arm,
                "n_categorical": len(unordered),
                "n_features": X_train.shape[1],
                **_common.score(model, test_X, y_test),
                "seconds": time.perf_counter() - start,
            }
            _common.append(row, args.out)


if __name__ == "__main__":
    main()
