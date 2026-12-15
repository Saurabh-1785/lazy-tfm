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
  such as ``"dinov2-large"``.

``--image-framing`` frames the images of every pretrained image encoder
(``image.Pretrained``'s ``framing``), which keeps its default if not given.

Each arm but ``tabular`` runs once for each reducer of ``--reducers``
(``"mlp"`` trains through the model, in ``LazyPipeline.fit``), each column
budget of ``--n-columns`` (``none`` keeps every column, which passes the
sources unchanged with ``"pca"``) and each weighting of
``--weights``. Every model of ``--models``, ``backend`` or
``backend:version``, runs at its defaults but for ``random_state``, set to
``--seed``, and the parameters of ``--param``, such as ``limix.bag_size=5000``
to cap LimiX's context. The run is the product of every option's values; a
subset names fewer values, and several runs can append to one ``--out``.

The datasets are MulTaBench's 40 regression tables and PLAsTiCC's Deep
Drilling Field objects (``"plasticc_ddf"``), each split by MulTaBench's
split (``size="10k"``: three folds repeated twice with seed 42, at most
10,000 training and 5,000 test rows). Columns of other types are dropped,
and dates become days since 1970. ``--n-train`` and ``--n-test`` cut the
rows further, for a quick run, drawn with ``--seed`` and ``--seed + 1``.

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
column budget and the weights (empty for ``none``), the step of training
that an adaptive reducer kept (``best_step_``), the CRPS, the CDE loss,
the NLL and the RMSE of the mean on the test rows, all from one prediction,
the seconds to fit (the first fit of a model loads its network) and to
score, the number of columns the model saw, and the peak memory of the row:
the process's resident memory, and the GPU memory torch allocated and
reserved. A dataset or a row that fails records its error, and the run goes
on. Each model starts from no loaded network, and torch may use at most
``--gpu-memory-gb`` GB (10^9 bytes) of the GPU
(``torch.cuda.set_per_process_memory_fraction``).

Beside ``--out``, ``<out>.manifest.json`` lists each run: its ``"run"``,
the value of the rows' ``run`` column, the commit and whether the checkout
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
import pathlib
import sys
import time
import traceback
from typing import Any

import _common
import numpy as np
import pandas as pd
import torch

import lazy
from lazy import _multabench
from lazy import datasets
from lazy import encoders
from lazy import image

DATASETS = (
    *(f"multabench_{name}" for name in sorted(_multabench.DATASETS)),
    "plasticc_ddf",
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
    "best_step",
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
)
"""The columns of the results, in order."""


def _load(
    name: str, data_home: str | None, images: bool
) -> tuple[pd.DataFrame, np.ndarray, dict[str, str]]:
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
    spec: str, modality: str, framing: str | None
) -> encoders.BaseEncoder:
    """The encoder a name of ``--<modality>-encoders`` gives.

    Args:
        spec: A modality, a registered encoder of ``modality``, or a network
            of the modality's pretrained encoder.
        modality: The kind of item, ``"image"``, ``"text"`` or ``"time"``.
        framing: The framing of a pretrained image encoder; ``None`` for
            its default.

    Returns:
        The unfitted encoder.
    """
    pretrained = encoders.DEFAULT_ENCODERS[modality]
    if spec == modality:
        name, params = pretrained, {}
    elif spec in encoders.list_encoders(modality):
        name, params = spec, {}
    else:
        name, params = pretrained, {"model": spec}
    if modality == "image" and name == pretrained and framing is not None:
        params["framing"] = framing
    return encoders.get_encoder(name, **params)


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


def _arm_encoders(
    arm: str, modalities: dict[str, str], args: argparse.Namespace
) -> list[dict[str, encoders.BaseEncoder]]:
    """The encoders of each column of items, one dict per setting of an arm.

    Args:
        arm: One of :data:`ARMS`.
        modalities: The modality of each column of items, by name.
        args: The options.

    Returns:
        The encoder of each column of items, by name: one dict for
        ``classical`` and ``pretrained``, one per combination of the
        encoders of the kinds of item present for ``encoders``, and none
        for ``tabular``.
    """
    if arm == "tabular":
        return []
    if arm == "classical":
        specs = [{kind: CLASSICAL[kind] for kind in modalities.values()}]
    elif arm == "pretrained":
        specs = [{kind: kind for kind in modalities.values()}]
        if "image" in specs[0]:
            specs[0]["image"] = args.image_model
    else:
        kinds = sorted(set(modalities.values()))
        options = [getattr(args, f"{kind}_encoders") for kind in kinds]
        specs = [
            dict(zip(kinds, chosen, strict=True))
            for chosen in itertools.product(*options)
        ]
    return [
        {
            column: _encoder(spec[kind], kind, args.image_framing)
            for column, kind in modalities.items()
        }
        for spec in specs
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


def _params(settings: Sequence[str]) -> dict[str, dict[str, Any]]:
    """The parameters of ``--param``, ``backend.name=value``, by backend.

    A value is read as JSON where it parses, and is text otherwise.
    """
    found: dict[str, dict[str, Any]] = {}
    for setting in settings:
        key, _, text = setting.partition("=")
        backend, _, name = key.partition(".")
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = text
        found.setdefault(backend, {})[name] = value
    return found


def _run(
    model: Any,
    train: tuple[pd.DataFrame, np.ndarray],
    test: tuple[pd.DataFrame, np.ndarray],
) -> dict[str, Any]:
    """Fits a model on a fold's training rows and scores its test rows."""
    (X_train, y_train), (X_test, y_test) = train, test
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fitted = time.perf_counter()
    scores = _common.score(model, X_test, y_test)
    estimator = getattr(model, "_final_estimator", model)
    return {
        **scores,
        "fit_seconds": fitted - start,
        "score_seconds": time.perf_counter() - fitted,
        "n_features": estimator.n_features_in_,
    }


def _settings(arm: str, args: argparse.Namespace) -> list[dict[str, Any]]:
    """The reducer, column budget and weights of each setting of an arm."""
    if arm == "tabular":
        return [{}]
    return [
        {
            "reducer": reducer,
            "n_columns": n_columns,
            "weights": None if weights == "none" else weights,
        }
        for reducer, n_columns, weights in itertools.product(
            args.reducers, args.n_columns, args.weights
        )
    ]


def _fold(
    model_spec: str,
    fold: int,
    data: tuple[pd.DataFrame, np.ndarray, dict[str, str]],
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
        settings = _settings(arm, args)
        columns_of = _arm_encoders(arm, modalities, args) or [{}]
        for columns, setting in itertools.product(columns_of, settings):
            row = {**base, "fold": fold, "arm": arm, **setting}
            row |= {"n_train": len(train[1]), "n_test": len(test[1])}
            with _common.peak_memory() as peaks:
                try:
                    row |= _describe(columns)
                    model = _model(model_spec, args)
                    row["version"] = model.get_params().get("version")
                    if arm != "tabular":
                        tabularizer = lazy.Tabularizer(
                            columns, random_state=args.seed, **setting
                        )
                        model = lazy.make_pipeline(tabularizer, model)
                    parts = tabular if arm == "tabular" else (train, test)
                    row |= _run(model, *parts)
                    if arm != "tabular":
                        row["best_step"] = getattr(model[0], "best_step_", None)
                except Exception as error:  # noqa: BLE001 - a benchmark records a failure and goes on.
                    traceback.print_exc()
                    row["error"] = _message(error)
            _write(row | peaks, args.out)


def _write(row: dict[str, Any], out: pathlib.Path) -> None:
    """Prints a row and appends it to ``out``, under :data:`COLUMNS`."""
    print(row, flush=True)
    pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(
        out, mode="a", header=not out.exists(), index=False
    )


def _digest(rows: np.ndarray) -> str:
    """The SHA-256 of row positions, as int64."""
    return hashlib.sha256(
        np.asarray(rows, dtype=np.int64).tobytes()
    ).hexdigest()


def _save(manifest: dict[str, Any], path: pathlib.Path) -> None:
    """Writes this run's entry of the manifest at ``path``, keeping others."""
    runs = json.loads(path.read_text())["runs"] if path.exists() else []
    runs = [run for run in runs if run["run"] != manifest["run"]]
    text = json.dumps({"runs": [*runs, manifest]}, indent=1, default=str)
    path.write_text(text + "\n")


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
        default=[],
        help="backend.name=value, a model's parameter; may repeat",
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
            help=f"the {kind} encoders of the encoders arm",
        )
    parser.add_argument(
        "--reducers",
        nargs="+",
        default=["pca"],
        help="the Tabularizer's reducer, such as pca or mlp",
    )
    parser.add_argument(
        "--n-columns",
        nargs="+",
        type=lambda text: None if text == "none" else int(text),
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
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-train", type=int, default=None)
    parser.add_argument("--n-test", type=int, default=None)
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument(
        "--image-model",
        default=image.Pretrained().model,
        choices=sorted(image.Pretrained.recipes),
        help="the pretrained image network of the pretrained arm",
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
    n_rows: int, args: argparse.Namespace
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """The positions of each fold's training and test rows, by fold."""
    folds = {}
    for fold in args.folds:
        train, test = _multabench.split(n_rows, fold, "10k")
        train = train[_common.draw(len(train), args.n_train, args.seed)]
        test = test[_common.draw(len(test), args.n_test, args.seed + 1)]
        folds[fold] = (train, test)
    return folds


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
    args.params = _params(args.param)
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = min(1.0, args.gpu_memory_gb * 1e9 / total)
        torch.cuda.set_per_process_memory_fraction(fraction)
    setup = _common.setup(*(spec.partition(":")[0] for spec in args.models))
    print(setup, flush=True)
    start = _now()
    manifest: dict[str, Any] = {
        "run": start,
        "commit": setup["commit"].removesuffix("-dirty"),
        "dirty": setup["commit"].endswith("-dirty"),
        "setup": setup,
        "command": [sys.argv[0], *(sys.argv[1:] if argv is None else argv)],
        "settings": vars(args),
        "split": SPLIT,
        "datasets": {},
        "started": start,
        "ended": None,
    }
    path = args.out.with_name(args.out.name + ".manifest.json")
    _save(manifest, path)
    for name in args.datasets:
        base = {"dataset": name, "run": start, "seed": args.seed}
        try:
            data = _load(name, args.data_home, not args.no_images)
        except Exception as error:  # noqa: BLE001 - a benchmark records a failure and goes on.
            traceback.print_exc()
            _write({**base, "error": _message(error)}, args.out)
            continue
        folds = _folds(len(data[1]), args)
        manifest["datasets"][name] = {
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
            backend = model_spec.partition(":")[0]
            params = json.dumps(args.params.get(backend, {}), sort_keys=True)
            model_base = {**base, "backend": backend, "params": params}
            for fold, rows in folds.items():
                _fold(model_spec, fold, data, rows, model_base, args)
    manifest["ended"] = _now()
    _save(manifest, path)


def _message(error: Exception) -> str:
    """An error as one short line for the results."""
    return f"{type(error).__name__}: {error}"[:300]


if __name__ == "__main__":
    main()
