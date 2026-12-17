# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The encoder benchmark (``benchmarks/encoders.py``), end to end on fakes.

TabPFN's fake and the fake encoder networks stand in for the downloads, and
a table of 30 rows with a text, an image and a series column stands in for
a dataset, so that each kind of arm and reducer runs on a CPU.
"""

import hashlib
import importlib.util
import json
import pathlib
import sys

import fakes
from fakes import encoders as fake_encoders
import numpy as np
import pandas as pd
import pytest
import tiny_classifiers

import lazy
from lazy import _multabench

torch = pytest.importorskip("torch")

BENCHMARKS = pathlib.Path(__file__).resolve().parents[2] / "benchmarks"

# The columns of TE-08's results, which the harness keeps.
TE08 = (
    "dataset",
    "fold",
    "arm",
    "backend",
    "version",
    "image_model",
    "image_framing",
    "n_train",
    "n_test",
    "crps",
    "nll",
    "rmse",
    "fit_seconds",
    "score_seconds",
    "n_features",
    "error",
)


def _table(name, data_home, images):
    """30 rows of a number, a category, a text, an image and a series."""
    del name, data_home, images  # The table is the same for every name.
    rng = np.random.default_rng(0)
    n = 30
    number = rng.normal(size=n)
    words = ("red", "green", "blue")
    X = pd.DataFrame(
        {
            "number": number,
            "kind": pd.Categorical(rng.choice(words, n)),
            "notes": [" ".join(rng.choice(words, 3)) for _ in range(n)],
            "cutout": list(rng.integers(0, 256, (n, 8, 8, 3), dtype=np.uint8)),
            "curve": list(rng.normal(size=(n, 40)).cumsum(axis=1)),
        }
    )
    y = number + 0.1 * rng.normal(size=n)
    return X, y, {"notes": "text", "cutout": "image", "curve": "time"}


@pytest.fixture(name="benchmark")
def _benchmark(monkeypatch, tmp_path):
    """The benchmark's module, on the fakes and the table of 30 rows."""
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    spec = importlib.util.spec_from_file_location(
        "encoder_benchmark", BENCHMARKS / "encoders.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fakes.install("tabpfn", monkeypatch)
    fake_encoders.install(monkeypatch, tmp_path / "weights")
    # The fakes run on the CPU, and the embeddings are cached in tmp_path.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("LAZY_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(module, "_load", _table)
    return module


def _run(benchmark, out, *options):
    """Runs the benchmark; returns its rows and its manifest's runs."""
    benchmark.main(
        [
            "--out",
            str(out),
            "--datasets",
            "tiny",
            *("--param", "tabpfn.n_estimators=2"),
            *("--param", "tabpfn.device=cpu"),
            *("--param", "tabpfn.progress=false"),
            # The pretrained embeddings side by side pass TabPFN's 500.
            *("--param", "tabpfn.ignore_pretraining_limits=true"),
            *options,
        ]
    )
    manifest = json.loads(
        out.with_name(out.name + ".manifest.json").read_text()
    )
    return pd.read_csv(out), manifest["runs"]


def test_every_kind_of_arm_and_reducer_scores_a_table_of_items(
    benchmark, tmp_path
):
    rows, runs = _run(
        benchmark,
        tmp_path / "results.csv",
        *("--arms", "tabular", "classical", "pretrained", "encoders"),
        *("--image-encoders", "clip-vit-base-patch16"),
        *("--text-encoders", "text_statistics"),
        *("--reducers", "pca", "mlp", "mlp:joint"),
        *("--n-columns", "4", "none"),
    )
    assert set(TE08) <= set(rows.columns)
    assert rows["error"].isna().all(), rows["error"].dropna().tolist()
    # One tabular row, and each other arm once per reducer and budget.
    assert len(rows) == 1 + 3 * 3 * 2
    scores = rows[["crps", "cde_loss", "nll", "rmse"]]
    assert np.isfinite(scores.to_numpy()).all()
    if sys.platform.startswith("linux"):
        assert np.isfinite(rows["peak_rss_mib"]).all()
    assert rows["peak_gpu_mib"].isna().all()
    encoded = rows.set_index("arm").drop(index="tabular")
    trained = encoded["reducer"].str.startswith("mlp")
    assert encoded.loc[trained, "best_step"].ge(0).all()
    assert encoded.loc[trained, "kept"].isin(["network", "default"]).all()
    assert encoded.loc[~trained, ["best_step", "kept"]].isna().all().all()
    assert (encoded.loc[encoded["n_columns"] == 4, "n_features"] <= 4).all()
    assert (
        encoded.loc["encoders", "image_encoder"]
        .eq("image_pretrained:clip-vit-base-patch16")
        .all()
    )
    assert encoded.loc["encoders", "text_encoder"].eq("text_statistics").all()
    assert encoded.loc["classical", "time_encoder"].eq("time_statistics").all()
    (run,) = runs
    assert rows["run"].eq(run["run"]).all() and run["ended"] is not None
    train, test = _multabench.split(30, 0, "10k")
    fold = run["datasets"]["tiny"]["folds"]["0"]
    digest = hashlib.sha256(train.astype(np.int64).tobytes()).hexdigest()
    assert fold["train_sha256"] == digest
    assert fold["n_train"] == len(train) and fold["n_test"] == len(test)


def test_a_kept_table_reaches_the_model_beside_the_items_reduced(
    benchmark, tmp_path
):
    rows, _ = _run(
        benchmark,
        tmp_path / "results.csv",
        *("--arms", "classical"),
        *("--n-columns", "2"),
        *("--table", "reduce", "keep"),
    )
    assert rows["error"].isna().all(), rows["error"].dropna().tolist()
    assert rows["table"].tolist() == ["reduce", "keep"]
    # The budget holds the table too, or the items alone beside the
    # table's two columns, the number and the category.
    assert rows["n_features"].tolist() == [2, 4]


def test_a_block_of_image_statistics_reaches_the_model_when_on(
    benchmark, tmp_path
):
    rows, _ = _run(
        benchmark,
        tmp_path / "results.csv",
        *("--arms", "classical", "encoders"),
        *("--image-encoders", "image_pixels"),
        *("--text-encoders", "text_statistics"),
        *("--n-columns", "none"),
        *("--statistics", "off", "on"),
    )
    assert rows["error"].isna().all(), rows["error"].dropna().tolist()
    assert rows["statistics"].tolist() == ["off", "on"] * 2
    features = rows["n_features"].tolist()
    # The pixels' block adds its statistics, passed whole without a budget;
    # a column of image_statistics, the classical arm's, gets no block that
    # would repeat it.
    width = len(lazy.image.Statistics().fit([]).get_feature_names_out())
    assert features[1] == features[0]
    assert features[3] - features[2] == width


def test_a_table_selected_reaches_the_model_and_old_names_are_mapped(
    benchmark, tmp_path
):
    rows, _ = _run(
        benchmark,
        tmp_path / "results.csv",
        *("--arms", "classical"),
        *("--n-columns", "4"),
        *("--table", "corr", "select"),
    )
    assert rows["error"].isna().all(), rows["error"].dropna().tolist()
    # The prototype's name is recorded as the shortcut it maps to.
    assert rows["table"].tolist() == ["corr", "qr"]
    assert rows["n_features"].le(4).all()
    with pytest.raises(SystemExit):
        benchmark._parser().parse_args(["--out", "x", "--n-columns", "a=b"])
    with pytest.raises(SystemExit):
        benchmark._parser().parse_args(["--out", "x", "--table", "select_cats"])


def test_a_row_that_fails_records_its_error_and_the_run_goes_on(
    benchmark, tmp_path
):
    rows, _ = _run(
        benchmark,
        tmp_path / "results.csv",
        *("--arms", "classical"),
        *("--reducers", "no-such-reducer", "pca"),
    )
    failed, passed = rows.iloc[0], rows.iloc[1]
    assert failed["error"].startswith("ValueError: reducer must be")
    assert pd.isna(passed["error"]) and np.isfinite(passed["crps"])


def test_a_file_of_other_columns_is_refused_before_anything_runs(
    benchmark, tmp_path
):
    out = tmp_path / "results.csv"
    out.write_text("dataset,crps,nll\n")
    with pytest.raises(ValueError, match="write the results to a new file"):
        _run(benchmark, out)
    assert out.read_text() == "dataset,crps,nll\n"


# -- classes ---------------------------------------------------------------

# The columns that a row of classes fills, and those of a regression.
CLASS_SCORES = (
    "log_loss",
    "brier",
    "accuracy",
    "balanced_accuracy",
    "ece",
    "n_classes",
)
REGRESSION_SCORES = ("crps", "cde_loss", "nll", "rmse")


def _classes_table(name, data_home, images):
    """90 rows of two numbers and a text, with three unbalanced classes."""
    del name, data_home, images  # The table is the same for every name.
    rng = np.random.default_rng(1)
    n = 90
    X = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "notes": [" ".join(rng.choice(["x", "y"], 3)) for _ in range(n)],
        }
    )
    # 60, 24 and 6 rows.
    y = np.repeat(np.array(["common", "middling", "rare"]), [60, 24, 6])
    return (
        X,
        pd.Categorical(rng.permutation(y), ordered=False),
        {"notes": "text"},
    )


def test_a_table_of_classes_gets_class_scores_on_stratified_folds(
    benchmark, monkeypatch, tmp_path
):
    tiny_classifiers.install_tabicl(monkeypatch, tmp_path)
    monkeypatch.setattr(benchmark, "_load", _classes_table)
    out = tmp_path / "results.csv"
    benchmark.main(
        [
            *("--out", str(out), "--datasets", "tiny", "--models", "tabicl"),
            *("--folds", "0", "1"),
            *("--arms", "tabular", "classical"),
            *("--param", "tabicl.n_estimators=2"),
            *("--param", "tabicl.device=cpu"),
            *("--param", "tabicl.progress=false"),
            *("--n-train", "45"),
        ]
    )
    rows = pd.read_csv(out)
    assert list(rows.columns) == list(benchmark.COLUMNS)
    assert rows["error"].isna().all(), rows["error"].dropna().tolist()
    assert rows["task"].eq("classification").all()
    assert np.isfinite(rows[list(CLASS_SCORES)].to_numpy()).all()
    assert rows["n_classes"].eq(3).all()
    assert rows[[*REGRESSION_SCORES, "rps"]].isna().all().all()
    assert ((rows["accuracy"] >= 0) & (rows["accuracy"] <= 1)).all()
    (run,) = json.loads(out.with_name(out.name + ".manifest.json").read_text())[
        "runs"
    ]
    assert run["datasets"]["tiny"]["task"] == "classification"
    # Each class keeps its share of every fold's rows, to within one.
    _, y, _ = _classes_table(None, None, None)
    args = benchmark._parser().parse_args(
        ["--out", "x", "--folds", "0", "1", "2", "--n-train", "45"]
    )
    for train, test in benchmark._folds(y, args).values():
        assert len(train) == 45
        for rows_ in (train, test):
            counts = pd.Series(y[rows_]).value_counts()
            expected = pd.Series({"common": 60, "middling": 24, "rare": 6})
            share = expected * len(rows_) / 90
            assert (abs(counts - share) <= 1).all(), counts


def test_a_regression_keeps_its_rows_and_scores_under_the_new_columns(
    benchmark, tmp_path
):
    """The old columns come first, in order, and the new ones are empty.

    All but ``task``; the folds are MulTaBench's, unstratified.
    """
    rows, runs = _run(benchmark, tmp_path / "results.csv", "--arms", "tabular")
    old, new = benchmark.COLUMNS[:33], benchmark.COLUMNS[33:]
    assert old[-1] == "error" and new[0] == "task"
    assert list(rows.columns) == [*old, *new]
    assert rows["task"].eq("regression").all()
    assert rows[[name for name in new if name != "task"]].isna().all().all()
    assert np.isfinite(rows[list(REGRESSION_SCORES)].to_numpy()).all()
    y = _table(None, None, None)[1]
    args = benchmark._parser().parse_args(["--out", "x"])
    ((train, test),) = benchmark._folds(y, args).values()
    expected = _multabench.split(len(y), 0, "10k")
    np.testing.assert_array_equal(train, expected[0])
    np.testing.assert_array_equal(test, expected[1])
    assert runs[0]["datasets"]["tiny"]["task"] == "regression"


def test_a_class_cut_keeps_every_class_even_one_of_a_single_row():
    common = _load_common()
    labels = np.array(["a"] * 50 + ["b"] * 9 + ["c"])
    rows = np.arange(100, 160)
    for seed in range(20):
        kept = common.draw_classes(rows, labels, 30, seed)
        assert len(kept) == 30 and np.all(np.diff(kept) > 0)
        counts = pd.Series(labels[kept - 100]).value_counts()
        # One row each first, then the shares by largest remainder.
        assert (counts["a"], counts["b"], counts["c"]) == (25, 4, 1)
    # Another seed draws other rows of each class.
    assert not np.array_equal(
        common.draw_classes(rows, labels, 30, 4),
        common.draw_classes(rows, labels, 30, 3),
    )
    np.testing.assert_array_equal(
        common.draw_classes(rows, labels, None, 3), rows
    )


# The classes of PLAsTiCC's DDF objects ("plasticc_ddf_classes"), by size.
PLASTICC_CLASSES = {
    "42": 15986,
    "90": 12640,
    "62": 2194,
    "52": 807,
    "88": 363,
    "67": 362,
    "92": 142,
    "993": 142,
    "95": 98,
    "15": 68,
    "65": 61,
    "992": 31,
    "991": 9,
    "6": 6,
    "53": 6,
    "994": 6,
    "16": 3,
    "64": 2,
}


def test_every_class_survives_a_small_training_cut_of_every_fold(benchmark):
    """PLAsTiCC's rarest classes, of 2 to 9 objects, in every fold's rows."""
    rng = np.random.default_rng(0)
    y = rng.permutation(
        np.repeat(list(PLASTICC_CLASSES), list(PLASTICC_CLASSES.values()))
    )
    args = benchmark._parser().parse_args(
        ["--out", "x", "--folds", *map(str, range(6)), "--n-train", "1000"]
    )
    for fold, (train, test) in benchmark._folds(y, args).items():
        assert len(train) == 1000
        assert set(y[train]) == set(PLASTICC_CLASSES), fold
        assert len(test) == 5000


def test_float_labeled_categorical_target_resolves_to_classification(
    benchmark,
):
    assert benchmark._task(pd.Categorical([-1.0, 0.0, 1.0])) == "classification"
    assert "plasticc_ddf_classes" in benchmark.DATASETS


def _load_common():
    """The benchmarks' shared module."""
    spec = importlib.util.spec_from_file_location(
        "benchmark_common", BENCHMARKS / "_common.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
