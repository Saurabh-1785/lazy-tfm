# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
r"""Models on tabular columns against models behind encoders (TE-08).

For each dataset, model and fold, fits the model on sets of features, the
arms, and scores it on the fold's test rows:

* ``tabular``: the columns of numbers, categories and dates; the columns of
  text, images and time series are dropped;
* ``classical``: those columns too, each item column encoded by the
  classical encoder of its modality and reduced by :class:`lazy.Tabularizer`;
* ``pretrained``: the same with each modality's pretrained encoder; for
  images, the network of ``--image-model``;
* ``encoders``: the same with an encoder of ``--image-encoders``,
  ``--text-encoders`` or ``--time-encoders`` for each kind of item, once
  for each combination of the kinds the dataset has. Each names a modality,
  for its default encoder, a registered encoder, such as
  ``"text_statistics"``, or a network of the modality's pretrained encoder,
  such as ``"dinov2-large"``. Names that give the same encoder run once.

The pretrained image encoder runs the network of ``--image-model`` wherever
no network is named (``"image"`` and ``"image_pretrained"``), and frames
every image as ``--image-framing`` says (``image.Pretrained``'s
``framing``), which keeps its default if not given.

Each arm but ``tabular`` runs once for each reducer of ``--reducers``
(``"mlp"`` trains through the model, in ``LazyPipeline.fit``, seeded with
``--seed``, with its default design; ``"mlp:<architecture>"``, such as
``"mlp:joint"``, with another), each column budget of ``--n-columns``
(``none`` keeps every column, which passes the sources unchanged with
``"pca"``), each weighting
of ``--weights`` and each ``table`` of ``--table``, a shortcut for the
table's ``lazy.Source`` (``corr``, the default, as the Tabularizer's,
``qr`` and ``leverage`` select some of the tabular columns, raw, in its share
of the budget; ``reduce`` makes them a source of the reduction, cut by the
reducer; ``pca``, ``pls`` and ``random`` project them; ``keep`` passes them
unchanged beside the reduced columns of items; the names of an earlier
prototype, ``select``, ``select_leverage`` and ``select_target``, are
``qr``, ``leverage`` and ``corr``) and each setting of ``--statistics``
(``on`` gives each image column a block of its statistics beside its
embedding, the Tabularizer's ``statistics=True``, the default; ``off``
gives none). Every model of
``--models``, ``backend`` or ``backend:version``, runs at its defaults but
for ``random_state``, set to ``--seed``, and the parameters of ``--param``:
``backend.name=value``, the value read as JSON where it parses (``5000``,
``true``, ``[1, 2]``) and as text otherwise, such as
``limix.bag_size=5000`` to cap LimiX's context. A parameter of a backend
that ``--models`` does not run is ignored, with a warning. The run is the
product of every option's values; a subset names fewer values, and several
runs can append to one ``--out``, which must then hold this benchmark's
columns.

The datasets are MulTaBench's 80 tables and PLAsTiCC's Deep Drilling Field
objects (``"plasticc_ddf"`` and ``"plasticc_ddf_classes"``). Each regression
table is split by MulTaBench's split (``size="10k"``: three folds repeated
twice with seed 42, at most 10,000 training and 5,000 test rows). Columns of
other types are dropped, and dates become days since 1970. ``--n-train`` and
``--n-test`` cut the rows further, for a quick run, drawn with ``--seed`` and
``--seed + 1``. ``--datasets`` may name a dataset of classes too, such as
PLAsTiCC's objects by class (``"plasticc_ddf_classes"``) or MulTaBench's
classification tables, whose targets are labels: their folds are stratified
(``RepeatedStratifiedKFold``, the same three folds repeated twice with seed
42), and every cut keeps a row of each class it has room for, then each class's
share of the rows (``_common.draw_classes``).

Run it from the repository root on a GPU, with the extras of the models
and encoders::

    uv sync --extra tabpfn --extra encoders --extra multabench
    uv run python benchmarks/encoders.py --out encoders.csv
    uv run python benchmarks/encoders.py --out runs.csv \
        --datasets multabench_book_price --models tabpfn tabicl \
        --arms tabular classical encoders \
        --text-encoders text bge-small-en-v1.5 \
        --reducers pca mlp --n-columns 120 none --weights equal none

It prints the setup, then appends one row per dataset, model, fold, arm and
setting to ``--out``: the encoder of each kind of item, the reducer, the
column budget, the weights (empty for ``none``) and the table, the step of
training that an adaptive reducer's network found best (``best_step_``)
and whether it kept that network or the default (``kept_``), the CRPS, the
CDE loss, the NLL and the RMSE of the mean on the test rows, all from one
prediction (for classes, the ``task`` column says ``classification``, and
the log loss, the Brier score, the accuracy, the balanced accuracy, the ECE,
the RPS of ordered classes and the number of classes replace those four),
the seconds to fit (the first fit of a model loads its network)
and to score, the number of columns the model saw, and the peak memory of
the row: the process's resident memory, and the GPU memory torch allocated
and reserved. A dataset or a row that fails, out of memory too, records its
error, and the run goes on. Each model starts from no loaded network, and
torch may use at most ``--gpu-memory-gb`` GB (10^9 bytes) of the GPU
(``torch.cuda.set_per_process_memory_fraction``).

Beside ``--out``, ``<out>.manifest.json`` lists each run: its ``"run"``,
the value of the rows' ``run`` column (the start time and a random suffix),
the commit and whether the checkout
was dirty, the machine, the GPU, the thread settings and the library
versions, the command line and the settings, the split and the SHA-256 of
each fold's training and test row positions, and when the run started and
ended. The pretrained encoders cache their embeddings, so a second fold, arm
or model encodes no item twice.
"""

import argparse
from collections.abc import Sequence
import datetime
import hashlib
import itertools
import json
import os
import pathlib
import sys
import time
import traceback
from typing import Any
import uuid
import warnings

import _common
import numpy as np
import pandas as pd
from sklearn import model_selection
import torch

import lazy
from lazy import _inputs
from lazy import _multabench
from lazy import datasets
from lazy import encoders
from lazy import image

ROOT = pathlib.Path(__file__).resolve().parent.parent
"""The checkout, whose commit the manifest records."""

DATASETS = (
    *(f"multabench_{name}" for name in sorted(_multabench.DATASETS)),
    "plasticc_ddf",
    "plasticc_ddf_classes",
)
"""Every dataset of the benchmark."""

ARMS = ("tabular", "classical", "pretrained", "encoders")
"""The sets of features each dataset can be fitted on."""

CLASSICAL = {
    "text": "text_hashing",
    "image": "image_statistics",
    "time": "time_statistics",
}
"""The classical encoder of each modality."""

SPLIT = (
    "MulTaBench's split of size '10k': fold f is fold f % 3 of repeat f // 3"
    " of a 3-fold split repeated twice with seed 42, its training and test"
    " rows cut to 10,000 and 5,000 with seed 42 + f; then at most --n-train"
    " of the training rows drawn with --seed, and at most --n-test of the"
    " test rows with --seed + 1. Positions are rows of load_dataset's X."
)
"""How the rows of each fold are chosen, for the manifest."""

CLASS_SPLIT = (
    "For a dataset of classes: fold f is fold f % 3 of repeat f // 3 of"
    " sklearn's RepeatedStratifiedKFold, 3 folds repeated twice with seed"
    " 42, its training and test rows cut to 10,000 and 5,000 with seed"
    " 42 + f; then at most --n-train of the training rows with --seed, and"
    " at most --n-test of the test rows with --seed + 1; every cut is"
    " _common.draw_classes, which keeps a row of every class it has room"
    " for, then each class's share."
)
"""How the rows of each fold of classes are chosen, for the manifest."""

COLUMNS = (
    "dataset",
    "fold",
    "arm",
    "backend",
    "version",
    "params",
    "image_encoder",
    "image_model",
    "image_framing",
    "text_encoder",
    "time_encoder",
    "reducer",
    "n_columns",
    "weights",
    "table",
    "statistics",
    "best_step",
    "kept",
    "seed",
    "n_train",
    "n_test",
    "crps",
    "cde_loss",
    "nll",
    "rmse",
    "fit_seconds",
    "score_seconds",
    "n_features",
    "peak_rss_mib",
    "peak_gpu_mib",
    "peak_gpu_reserved_mib",
    "run",
    "error",
    # Added for classes, after the columns of the first runs.
    "task",
    "log_loss",
    "brier",
    "accuracy",
    "balanced_accuracy",
    "ece",
    "rps",
    "n_classes",
)
"""The columns of the results, in order."""


def _load(
    name: str, data_home: str | None, images: bool
) -> tuple[pd.DataFrame, np.ndarray | pd.Categorical, dict[str, str]]:
    """A whole dataset: the columns a model can read, its target, modalities.

    Args:
        name: The dataset.
        data_home: The ``data_home`` argument of ``load_dataset``.
        images: Whether to load MulTaBench's images.

    Returns:
        The item columns and the columns of numbers, categories and dates
        (as days), the target, and the modalities of the item columns.
    """
    options = {"images": images} if name.startswith("multabench_") else {}
    dataset = datasets.load_dataset(name, data_home=data_home, **options)
    X = dataset.X
    keep = [
        column
        for column in X
        if column in dataset.modalities
        or isinstance(X[column].dtype, pd.CategoricalDtype)
        or pd.api.types.is_numeric_dtype(X[column])
        or pd.api.types.is_datetime64_any_dtype(X[column])
    ]
    return _common.days(X[keep]), dataset.y, dataset.modalities


def _encoder(
    spec: str, modality: str, args: argparse.Namespace
) -> encoders.BaseEncoder:
    """The encoder a name of ``--<modality>-encoders`` gives.

    Args:
        spec: A modality, a registered encoder of ``modality``, or a network
            of the modality's pretrained encoder.
        modality: The kind of item, ``"image"``, ``"text"`` or ``"time"``.
        args: The options, whose ``image_model`` and ``image_framing`` the
            pretrained image encoder takes.

    Returns:
        The unfitted encoder.
    """
    pretrained = encoders.DEFAULT_ENCODERS[modality]
    if spec in encoders.list_encoders(modality):
        name, params = spec, {}
    else:
        name = pretrained
        params = {} if spec == modality else {"model": spec}
    if modality == "image" and name == pretrained:
        params.setdefault("model", args.image_model)
        if args.image_framing is not None:
            params["framing"] = args.image_framing
    return encoders.get_encoder(name, **params)


def _unique(
    specs: Sequence[str], modality: str, args: argparse.Namespace
) -> list[str]:
    """``specs`` without those that give the same encoder as an earlier one."""
    found: dict[str, str] = {}
    for spec in specs:
        found.setdefault(_name(_encoder(spec, modality, args)), spec)
    return list(found.values())


def _check_encoders(spec: str, modality: str) -> str:
    """``spec`` if :func:`_encoder` knows it, for the parser.

    Raises:
        argparse.ArgumentTypeError: If it is none of what
            :func:`_encoder` takes.
    """
    networks = type(encoders.get_encoder(modality)).recipes
    known = [modality, *encoders.list_encoders(modality), *networks]
    if spec not in known:
        raise argparse.ArgumentTypeError(
            f"{spec!r} is not one of {', '.join(known)}"
        )
    return spec


def _arm_specs(
    arm: str, modalities: dict[str, str], args: argparse.Namespace
) -> list[dict[str, str]]:
    """What encodes each kind of item, one dict per setting of an arm.

    Args:
        arm: One of :data:`ARMS`.
        modalities: The modality of each column of items, by name.
        args: The options, with ``encoders``, the names of the encoders
            arm's encoders of each kind, without repeats.

    Returns:
        The name of the encoder of each kind of item present, as
        :func:`_encoder` takes it: one dict for ``classical`` and
        ``pretrained``, one per combination for ``encoders``, and an empty
        one for ``tabular``.
    """
    kinds = sorted(set(modalities.values()))
    if arm == "tabular":
        return [{}]
    if arm == "classical":
        return [{kind: CLASSICAL[kind] for kind in kinds}]
    if arm == "pretrained":
        return [{kind: kind for kind in kinds}]
    options = [args.encoders[kind] for kind in kinds]
    return [
        dict(zip(kinds, chosen, strict=True))
        for chosen in itertools.product(*options)
    ]


def _name(encoder: encoders.BaseEncoder) -> str:
    """An encoder's registered name, and its network's if it has one."""
    name = next(
        key for key, cls in encoders.ENCODERS.items() if type(encoder) is cls
    )
    model = getattr(encoder, "model", None)
    return name if model is None else f"{name}:{model}"


def _describe(columns: dict[str, encoders.BaseEncoder]) -> dict[str, Any]:
    """The row's columns that name the encoder of each kind of item."""
    row: dict[str, Any] = {}
    for encoder in columns.values():
        row[f"{encoder.modality}_encoder"] = _name(encoder)
        if isinstance(encoder, image.Pretrained):
            row["image_model"] = encoder.model
            row["image_framing"] = encoder.framing
    return row


def _model(spec: str, args: argparse.Namespace) -> lazy.LazyModel:
    """The unfitted model of ``backend`` or ``backend:version``."""
    backend, _, version = spec.partition(":")
    params = {"random_state": args.seed, **args.params.get(backend, {})}
    if version:
        params["version"] = version
    return lazy.LazyModel(backend, **params)


def _param(text: str) -> tuple[str, str, Any]:
    """A ``--param``, ``backend.name=value``, for the parser.

    The value is read as JSON where it parses, and is text otherwise.

    Raises:
        argparse.ArgumentTypeError: If ``text`` is not of that form, or
            sets ``random_state``, which ``--seed`` sets.
    """
    key, equals, value = text.partition("=")
    backend, dot, name = key.partition(".")
    if not (equals and dot and backend and name):
        raise argparse.ArgumentTypeError(f"{text!r} is not backend.name=value")
    if name == "random_state":
        raise argparse.ArgumentTypeError("--seed sets random_state")
    try:
        return backend, name, json.loads(value)
    except json.JSONDecodeError:
        return backend, name, value


def _budget(text: str) -> int | None:
    """A value of ``--n-columns``, for the parser: ``none`` or an integer.

    Raises:
        argparse.ArgumentTypeError: If it is neither.
    """
    try:
        return None if text == "none" else int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is neither an integer nor none"
        ) from None


# The values of ``--table`` that an earlier prototype named otherwise.
_PROTOTYPE_TABLES = {
    "select": "qr",
    "select_leverage": "leverage",
    "select_target": "corr",
}


def _task(y: Any) -> str:
    """``"classification"`` if lazy resolves ``y`` to classes."""
    return "classification" if _inputs.are_classes(y) else "regression"


def _run(
    model: Any,
    train: tuple[pd.DataFrame, np.ndarray | pd.Categorical],
    test: tuple[pd.DataFrame, np.ndarray | pd.Categorical],
) -> dict[str, Any]:
    """Fits a model on a fold's training rows and scores its test rows."""
    (X_train, y_train), (X_test, y_test) = train, test
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fitted = time.perf_counter()
    if _task(y_train) == "classification":
        scores = _common.score_classes(model, X_test, y_test)
    else:
        scores = _common.score(model, X_test, y_test)
    estimator = getattr(model, "_final_estimator", model)
    return {
        **scores,
        "fit_seconds": fitted - start,
        "score_seconds": time.perf_counter() - fitted,
        "n_features": estimator.n_features_in_,
    }


def _settings(arm: str, args: argparse.Namespace) -> list[dict[str, Any]]:
    """The reducer, budget, weights, table and statistics of each setting."""
    if arm == "tabular":
        return [{}]
    return [
        {
            "reducer": reducer,
            "n_columns": n_columns,
            "weights": None if weights == "none" else weights,
            "table": table,
            "statistics": statistics,
        }
        for reducer, n_columns, weights, table, statistics in (
            itertools.product(
                args.reducers,
                args.n_columns,
                args.weights,
                args.table,
                args.statistics,
            )
        )
    ]


def _row(
    model_spec: str,
    arm: str,
    spec: dict[str, str],
    setting: dict[str, Any],
    parts: tuple[tuple[pd.DataFrame, np.ndarray | pd.Categorical], ...],
    modalities: dict[str, str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Fits and scores one row's model.

    The model lives only in this call, so that it is released before the
    next row's memory is measured.

    Returns:
        The row's encoders, version, scores, times and columns, or its
        error.
    """
    found: dict[str, Any] = {}
    try:
        columns = {
            column: _encoder(spec[kind], kind, args)
            for column, kind in modalities.items()
            if arm != "tabular"
        }
        found |= _describe(columns)
        model = _model(model_spec, args)
        found["version"] = model.get_params().get("version")
        if arm != "tabular":
            reducer = setting["reducer"]
            if reducer == "mlp" or reducer.startswith("mlp:"):
                design = reducer.partition(":")[2]
                reducer = encoders.AdaptiveReducer(
                    **({"architecture": design} if design else {}),
                    random_state=args.seed,
                )
            tabularizer = lazy.Tabularizer(
                columns,
                n_columns=setting["n_columns"],
                weights=setting["weights"],
                table=setting["table"],
                statistics=setting["statistics"] == "on",
                reducer=reducer,
                random_state=args.seed,
            )
            model = lazy.make_pipeline(tabularizer, model)
        found |= _run(model, *parts)
        if arm != "tabular":
            found["best_step"] = getattr(model[0], "best_step_", None)
            found["kept"] = getattr(model[0], "kept_", None)
    except Exception as error:  # noqa: BLE001 - a benchmark records a failure and goes on.
        traceback.print_exc()
        found["error"] = _message(error)
    return found


def _fold(
    model_spec: str,
    fold: int,
    data: tuple[pd.DataFrame, np.ndarray | pd.Categorical, dict[str, str]],
    rows: tuple[np.ndarray, np.ndarray],
    base: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    """Runs every arm and setting of one model on one fold."""
    X, y, modalities = data
    train = (X.iloc[rows[0]], y[rows[0]])
    test = (X.iloc[rows[1]], y[rows[1]])
    tabular = (
        (train[0].drop(columns=list(modalities)), train[1]),
        (test[0].drop(columns=list(modalities)), test[1]),
    )
    for arm in args.arms:
        specs = _arm_specs(arm, modalities, args)
        for spec, setting in itertools.product(specs, _settings(arm, args)):
            row = {**base, "fold": fold, "arm": arm, **setting}
            row |= {f"{kind}_encoder": name for kind, name in spec.items()}
            row |= {"n_train": len(train[1]), "n_test": len(test[1])}
            parts = tabular if arm == "tabular" else (train, test)
            with _common.peak_memory() as peaks:
                row |= _row(
                    model_spec, arm, spec, setting, parts, modalities, args
                )
            _write(row | peaks, args.out)


def _write(row: dict[str, Any], out: pathlib.Path) -> None:
    """Prints a row and appends it to ``out``, under :data:`COLUMNS`."""
    _common.append({column: row.get(column) for column in COLUMNS}, out)


def _digest(rows: np.ndarray) -> str:
    """The SHA-256 of row positions, as int64."""
    return hashlib.sha256(
        np.asarray(rows, dtype=np.int64).tobytes()
    ).hexdigest()


def _save(manifest: dict[str, Any], path: pathlib.Path) -> None:
    """Writes this run's entry of the manifest at ``path``, keeping others.

    The file is replaced whole, so that it is never left half written.

    Raises:
        ValueError: If ``path`` holds no manifest of this benchmark.
    """
    runs = []
    if path.exists():
        try:
            runs = json.loads(path.read_text())["runs"]
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise ValueError(
                f"{path} is not a manifest of this benchmark ({error!r}):"
                " move it away, or write the results to another --out"
            ) from error
    runs = [run for run in runs if run["run"] != manifest["run"]]
    text = json.dumps({"runs": [*runs, manifest]}, indent=1, default=str)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text + "\n")
    os.replace(temporary, path)


def _parser() -> argparse.ArgumentParser:
    """The options of :func:`main`."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["tabpfn"],
        help="backend or backend:version, each at its defaults",
    )
    parser.add_argument(
        "--param",
        action="append",
        type=_param,
        default=[],
        help="backend.name=value, a model's parameter, the value read as"
        " JSON where it parses and as text otherwise; may repeat",
    )
    parser.add_argument(
        "--folds", type=int, nargs="+", choices=range(6), default=[0]
    )
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS[:3])
    for kind in CLASSICAL:
        parser.add_argument(
            f"--{kind}-encoders",
            nargs="+",
            type=lambda spec, kind=kind: _check_encoders(spec, kind),
            default=[kind],
            help=f"the {kind} encoders of the encoders arm: {kind} (its"
            " default), a registered encoder or a pretrained network",
        )
    parser.add_argument(
        "--reducers",
        nargs="+",
        default=["pca"],
        help="the Tabularizer's reducer, such as pca, mlp or mlp:joint (an"
        " AdaptiveReducer's architecture)",
    )
    parser.add_argument(
        "--n-columns",
        nargs="+",
        type=_budget,
        default=[120],
        help="the Tabularizer's n_columns; none keeps every column",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        choices=("equal", "none"),
        default=["equal"],
        help="the Tabularizer's weights; none leaves each column its own",
    )
    parser.add_argument(
        "--table",
        nargs="+",
        type=lambda text: _PROTOTYPE_TABLES.get(text, text),
        choices=(
            "reduce",
            "keep",
            "pca",
            "pls",
            "random",
            "corr",
            "qr",
            "leverage",
        ),
        default=["corr"],
        help="the Tabularizer's table, a shortcut for its lazy.Source:"
        " reduce makes the tabular columns a source of the reduction; pca,"
        " pls and random project them; corr, qr and leverage select some;"
        " keep passes them unchanged (select, select_leverage and"
        " select_target are qr, leverage and corr)",
    )
    parser.add_argument(
        "--statistics",
        nargs="+",
        choices=("off", "on"),
        default=["on"],
        help="the Tabularizer's statistics: on gives each image column a"
        " block of its statistics beside its embedding",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-train", type=int, default=None)
    parser.add_argument("--n-test", type=int, default=None)
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument(
        "--image-model",
        default=image.Pretrained().model,
        choices=sorted(image.Pretrained.recipes),
        help="the pretrained image network wherever none is named",
    )
    parser.add_argument(
        "--image-framing",
        default=None,
        choices=("crop", "pad", "native"),
        help="how every pretrained image network frames an image",
    )
    parser.add_argument(
        "--gpu-memory-gb",
        type=float,
        default=14.0,
        help="the most GPU memory torch may use, in GB (10^9 bytes)",
    )
    parser.add_argument("--data-home", default=None)
    return parser


def _folds(
    y: np.ndarray | pd.Categorical, args: argparse.Namespace
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """The positions of each fold's training and test rows, by fold.

    Args:
        y: The dataset's targets, shape (n_rows,): float64, or labels,
            whose folds and cuts are stratified.
        args: The options, with ``folds``, ``n_train``, ``n_test`` and
            ``seed``.

    Returns:
        The sorted positions of the training and test rows of each fold.
    """
    if _task(y) == "regression":
        folds = {}
        for fold in args.folds:
            train, test = _multabench.split(len(y), fold, "10k")
            train = train[_common.draw(len(train), args.n_train, args.seed)]
            test = test[_common.draw(len(test), args.n_test, args.seed + 1)]
            folds[fold] = (train, test)
        return folds
    # MulTaBench's scheme (_multabench.split), stratified.
    scheme = _multabench._FOLDS, _multabench._REPEATS, _multabench._SEED  # noqa: SLF001 - lazy's own split.
    cap = _multabench._MAX_TRAIN, _multabench._MAX_TEST  # noqa: SLF001 - as above.
    n_splits, n_repeats, seed = scheme
    splits = list(
        model_selection.RepeatedStratifiedKFold(
            n_splits=n_splits, n_repeats=n_repeats, random_state=seed
        ).split(np.zeros(len(y)), y)
    )
    folds = {}
    for fold in args.folds:
        train, test = splits[fold]
        train = _common.draw_classes(train, y[train], cap[0], seed + fold)
        test = _common.draw_classes(test, y[test], cap[1], seed + fold)
        train = _common.draw_classes(train, y[train], args.n_train, args.seed)
        test = _common.draw_classes(test, y[test], args.n_test, args.seed + 1)
        folds[fold] = (train, test)
    return folds


def _model_base(
    model_spec: str, base: dict[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    """``base`` with the backend, the version asked for and the params."""
    backend, _, version = model_spec.partition(":")
    params = json.dumps(args.params.get(backend, {}), sort_keys=True)
    return {
        **base,
        "backend": backend,
        "version": version or None,
        "params": params,
    }


def _now() -> str:
    """The time in UTC, in ISO 8601 to the second."""
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def main(argv: Sequence[str] | None = None) -> None:
    """Runs every dataset, model, fold, arm and setting asked for.

    Args:
        argv: The command line, without the program; ``sys.argv[1:]`` if
            ``None``.
    """
    args = _parser().parse_args(argv)
    backends = [spec.partition(":")[0] for spec in args.models]
    args.params = {}
    for backend, name, value in args.param:
        if backend not in backends:
            warnings.warn(
                f"--param {backend}.{name} is ignored: --models does not run"
                f" {backend}",
                stacklevel=1,
            )
        args.params.setdefault(backend, {})[name] = value
    args.encoders = {
        kind: _unique(getattr(args, f"{kind}_encoders"), kind, args)
        for kind in CLASSICAL
    }
    _common.check_header(args.out, COLUMNS)
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = min(1.0, args.gpu_memory_gb * 1e9 / total)
        torch.cuda.set_per_process_memory_fraction(fraction)
    setup = _common.setup(*backends, root=ROOT)
    print(setup, flush=True)
    start = _now()
    run = f"{start}-{uuid.uuid4().hex[:8]}"
    manifest: dict[str, Any] = {
        "run": run,
        "commit": setup["commit"].removesuffix("-dirty"),
        "dirty": setup["commit"].endswith("-dirty"),
        "setup": setup,
        "command": [sys.argv[0], *(sys.argv[1:] if argv is None else argv)],
        "settings": vars(args),
        "split": SPLIT,
        "class_split": CLASS_SPLIT,
        "datasets": {},
        "started": start,
        "ended": None,
    }
    path = args.out.with_name(args.out.name + ".manifest.json")
    _save(manifest, path)
    for name in args.datasets:
        base = {"dataset": name, "run": run, "seed": args.seed}
        try:
            data = _load(name, args.data_home, not args.no_images)
        except Exception as error:  # noqa: BLE001 - a benchmark records a failure and goes on.
            traceback.print_exc()
            for model_spec in args.models:
                row = _model_base(model_spec, base, args)
                _write({**row, "error": _message(error)}, args.out)
            continue
        folds = _folds(data[1], args)
        task = _task(data[1])
        base["task"] = task
        manifest["datasets"][name] = {
            "task": task,
            "n_rows": len(data[1]),
            "modalities": data[2],
            "folds": {
                fold: {
                    "n_train": len(train),
                    "n_test": len(test),
                    "train_sha256": _digest(train),
                    "test_sha256": _digest(test),
                }
                for fold, (train, test) in folds.items()
            },
        }
        _save(manifest, path)
        for model_spec in args.models:
            # Every model starts from no loaded network, so that the GPU
            # holds one model's at a time.
            lazy.clear_model_cache()
            model_base = _model_base(model_spec, base, args)
            for fold, rows in folds.items():
                _fold(model_spec, fold, data, rows, model_base, args)
    manifest["ended"] = _now()
    _save(manifest, path)


def _message(error: Exception) -> str:
    """An error as one short line for the results."""
    return f"{type(error).__name__}: {error}"[:300]


if __name__ == "__main__":
    main()
