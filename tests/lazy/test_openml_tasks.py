# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""TabArena's and OpenML-CTR23's tasks, loaded through lazy.datasets.

A small split file, written as OpenML writes them, stands in for each
task's, and a fake ``fetch_openml`` serves a table of as many rows, so the
loader runs offline.
"""

import os
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn import datasets as sklearn_datasets
from sklearn import utils as sklearn_utils

import lazy
from lazy import _ctr23
from lazy import _inputs
from lazy import _openml_tasks
from lazy import _tabarena
from lazy import datasets

N_ROWS = 6
NAME = "tabarena_houses"


def _write_splits(path, assignments):
    """Writes a split file: one (repeat, fold) -> test rows per entry.

    Every other row of the dataset is a training row of that fold.
    """
    lines = [
        "@relation small_splits",
        "",
        "@attribute type {TRAIN,TEST}",
        "@attribute rowid numeric",
        "@attribute repeat numeric",
        "@attribute fold numeric",
        "",
        "@data",
    ]
    for (repeat, fold), test in assignments.items():
        for row in range(N_ROWS):
            kind = "TEST" if row in test else "TRAIN"
            lines.append(f"{kind},{row},{repeat},{fold}")
    path.write_text("\n".join(lines) + "\n")
    return path


# Two repeats of three folds, each test fold of two rows, the second repeat
# a permutation of the first, so every split differs.
ASSIGNMENTS = {
    (0, 0): {0, 1},
    (0, 1): {2, 3},
    (0, 2): {4, 5},
    (1, 0): {1, 4},
    (1, 1): {0, 5},
    (1, 2): {2, 3},
}


def _no_download(*args, **kwargs):
    """Stands in for a loader where nothing may download."""
    raise AssertionError("a file was downloaded")


@pytest.fixture
def small_task(monkeypatch, tmp_path):
    """Serves NAME offline: a table of N_ROWS rows and a small split file.

    Returns:
        The split file the loader reads.
    """
    entry = datasets._REGISTRY[NAME]
    task = entry.openml_task
    path = _write_splits(tmp_path / task.filename, ASSIGNMENTS)

    def checked_file(filename, url, root, name):
        assert (filename, url, name) == (task.filename, task.url, NAME)
        return path

    def fetch_openml(*, data_id, data_home, target_column, as_frame, parser):
        assert (data_id, target_column, parser) == (
            entry.data_id,
            entry.target,
            entry.parser,
        )
        frame = pd.DataFrame({"x": np.arange(N_ROWS, dtype=np.float64)})
        target = pd.Series(10.0 * np.arange(N_ROWS), name=target_column)
        return sklearn_utils.Bunch(data=frame, target=target)

    monkeypatch.setattr(datasets, "_checked_file", checked_file)
    monkeypatch.setattr(sklearn_datasets, "fetch_openml", fetch_openml)
    return path


@pytest.mark.parametrize("fold", range(6))
def test_split_k_is_fold_k_mod_3_of_repeat_k_div_3(small_task, fold):
    train, test = datasets.load_dataset(NAME, split=True, fold=fold)
    expected = sorted(ASSIGNMENTS[divmod(fold, 3)])
    assert test.X.index.tolist() == expected
    assert train.X.index.tolist() == sorted(set(range(N_ROWS)) - set(expected))
    # The rows keep their labels, and the target goes with its features.
    np.testing.assert_array_equal(test.y, 10.0 * test.X["x"].to_numpy())


def test_without_a_split_the_whole_table_loads_without_the_split_file(
    small_task, monkeypatch
):
    monkeypatch.setattr(datasets, "_checked_file", _no_download)
    dataset = datasets.load_dataset(NAME)
    assert len(dataset) == N_ROWS
    task_id = datasets._REGISTRY[NAME].openml_task.task_id
    assert dataset.source == f"OpenML task {task_id}"


def test_a_split_file_that_misses_a_row_is_refused(tmp_path):
    path = _write_splits(tmp_path / "splits.arff", ASSIGNMENTS)
    with pytest.raises(OSError, match="does not split the 7 rows"):
        _openml_tasks.split(path, _tabarena.TASKS["houses"], N_ROWS + 1, 0)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"fold": 1}, "pass split=True"),
        ({"split": True, "fold": 9}, "fold must be an integer from 0 to 8"),
        ({"split": True, "fold": True}, "fold must be an integer"),
        ({"split": True, "fold": 1.0}, "fold must be an integer"),
    ],
)
def test_a_bad_fold_is_refused_before_any_download(
    monkeypatch, options, message
):
    monkeypatch.setattr(sklearn_datasets, "fetch_openml", _no_download)
    monkeypatch.setattr(datasets, "_checked_file", _no_download)
    with pytest.raises(ValueError, match=message):
        datasets.load_dataset(NAME, **options)


SUITES = {"tabarena": _tabarena.TASKS, "ctr23": _ctr23.TASKS}
NAMES = [f"tabarena_{name}" for name in _tabarena.TASKS] + [
    f"ctr23_{name}" for name in _ctr23.TASKS
]


@pytest.mark.parametrize(("prefix", "count"), [("tabarena", 51), ("ctr23", 35)])
def test_every_task_of_a_suite_is_listed(prefix, count):
    table = datasets.list_datasets()
    names = [n for n in table.index if n.startswith(f"{prefix}_")]
    assert names == [f"{prefix}_{name}" for name in SUITES[prefix]]
    assert len(names) == count
    for task in SUITES[prefix].values():
        if task.task == "classification":
            assert task.n_classes is not None and task.n_classes >= 2
        else:
            assert task.n_classes is None
    if prefix == "tabarena":
        assert table.loc[names, "task"].value_counts().to_dict() == {
            "classification": 38,
            "regression": 13,
        }


@pytest.mark.parametrize(
    ("name", "n_splits"),
    [
        ("tabarena_qsar_fish_toxicity", 30),
        ("tabarena_houses", 9),
        ("ctr23_cars", 100),
        ("ctr23_moneyball", 10),
    ],
)
def test_each_suite_uses_the_splits_its_openml_tasks_hold(name, n_splits):
    # The repeats each suite's rule gives, read from the OpenML task
    # records and TabArena's metadata, on each side of the threshold.
    assert datasets._REGISTRY[name].openml_task.n_splits == n_splits


@pytest.mark.parametrize("name", NAMES)
def test_every_task_loads_its_pinned_dataset(monkeypatch, name):
    entry = datasets._REGISTRY[name]
    task = entry.openml_task
    calls = []

    def fetch_openml(*, data_id, data_home, target_column, as_frame, parser):
        calls.append((data_id, target_column, as_frame, parser))
        # Twelve rows, so that an ordered column holds all its categories,
        # as the source's does.
        frame = pd.DataFrame(np.zeros((12, task.n_features)))
        for column, categories in task.ordered.items():
            frame[column] = np.resize(categories, 12)
        frame = frame.iloc[:, -task.n_features :]
        return sklearn_utils.Bunch(data=frame, target=pd.Series(np.arange(12)))

    monkeypatch.setattr(sklearn_datasets, "fetch_openml", fetch_openml)
    dataset = datasets.load_dataset(name)
    assert calls == [(task.data_id, task.target, True, task.parser)]
    assert dataset.source == f"OpenML task {task.task_id}"
    assert dataset.url == f"https://www.openml.org/t/{task.task_id}"
    assert dataset.task == task.task
    if task.task == "classification":
        assert isinstance(dataset.y, pd.Categorical)
        assert not dataset.y.ordered
    else:
        assert dataset.y.dtype == np.float64
    assert dataset.X.shape[1] == entry.n_features == task.n_features


def _anneal_fetch_openml(**kwargs):
    del kwargs
    frame = pd.DataFrame(np.zeros((N_ROWS, 38)))
    target = pd.Series(
        pd.Categorical(
            ["1", "2", "3", "U", "5", "1"],
            categories=["5", "U", "3", "2", "1", "unused"],
            ordered=True,
        )
    )
    return sklearn_utils.Bunch(data=frame, target=target)


def test_classification_task_splits_as_unordered_categorical(
    monkeypatch, tmp_path
):
    split_file = _write_splits(tmp_path / "splits.arff", ASSIGNMENTS)
    monkeypatch.setattr(sklearn_datasets, "fetch_openml", _anneal_fetch_openml)
    monkeypatch.setattr(datasets, "_checked_file", lambda *a, **kw: split_file)
    train, test = datasets.load_dataset("tabarena_anneal", split=True, fold=0)
    assert train.task == test.task == "classification"
    assert isinstance(train.y, pd.Categorical)
    assert isinstance(test.y, pd.Categorical)
    assert not train.y.ordered and not test.y.ordered
    assert "unused" not in train.y.categories
    assert len(train) == 4 and len(test) == 2

    X_tr, X_te, y_tr, y_te = datasets.load_dataset(
        "tabarena_anneal", split=True, return_X_y=True, fold=0
    )
    assert X_tr.shape == (4, 38) and X_te.shape == (2, 38)
    assert isinstance(y_tr, pd.Categorical) and not y_tr.ordered
    assert isinstance(y_te, pd.Categorical) and not y_te.ordered
    assert "unused" not in y_tr.categories


@pytest.mark.skipif(
    os.environ.get("LAZY_RUN_NETWORK_TESTS") != "1",
    reason="set LAZY_RUN_NETWORK_TESTS=1 to run tests that download data",
)
@pytest.mark.parametrize(
    "name",
    ["tabarena_houses", "tabarena_anneal", "tabarena_diabetes", "ctr23_cars"],
)
def test_the_real_task_splits_its_rows_as_its_suite_states(name):
    task = datasets._REGISTRY[name].openml_task
    train, test = datasets.load_dataset(
        name, split=True, fold=task.n_splits - 1
    )
    assert len(train) + len(test) == task.n_rows
    assert train.X.shape[1] == task.n_features
    assert train.task == test.task == task.task
    if task.task == "classification":
        assert isinstance(train.y, pd.Categorical) and not train.y.ordered
        assert isinstance(test.y, pd.Categorical) and not test.y.ordered
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert _inputs.resolve_task("auto", train.y) == "classification"
        assert not caught
    assert set(train.X.index).isdisjoint(test.X.index)


@pytest.mark.checkpoint
@pytest.mark.skipif(
    os.environ.get("LAZY_RUN_NETWORK_TESTS") != "1",
    reason="set LAZY_RUN_NETWORK_TESTS=1 to run tests that download data",
)
def test_a_real_tabarena_classifier_fits_with_auto_task():
    train, test = datasets.load_dataset("tabarena_diabetes", split=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = lazy.LazyModel(
            "tabpfn",
            version="v3.5-fast",
            n_estimators=2,
            device="cpu",
            progress=False,
            random_state=0,
        ).fit(train.X, train.y)
    assert not caught
    assert model.task_ == "classification"
    assert model.predict_proba(test.X).shape == (len(test), 2)


def test_forest_fires_text_months_and_days_load_as_ordered_categories(
    monkeypatch,
):
    def fetch_openml(*, data_id, data_home, target_column, as_frame, parser):
        # The months and days in another order than their own.
        months = "oct jan feb mar apr may jun jul aug sep nov dec".split()
        days = "sun mon tue wed thu fri sat".split()
        frame = pd.DataFrame({"month": months, "day": np.resize(days, 12)})
        return sklearn_utils.Bunch(data=frame, target=pd.Series(np.zeros(12)))

    monkeypatch.setattr(sklearn_datasets, "fetch_openml", fetch_openml)
    X = datasets.load_dataset("ctr23_forest_fires").X
    assert X["month"].cat.ordered and X["day"].cat.ordered
    assert X["month"].cat.codes.iloc[0] == 9
    assert X["day"].cat.codes.iloc[0] == 6
