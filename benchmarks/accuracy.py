# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
r"""Scores real models on lazy's datasets, against another commit if asked.

For each ``backend:version`` of ``--models``, each dataset and each seed,
fits the model on ``--n-train`` rows and scores ``--n-test`` other rows,
drawn with that seed. A dataset too small for both is split 70/30. Text,
image and series columns are dropped, and dates become days since 1970. Each
case reports what :meth:`lazy.base.BaseDensityRegressor.evaluate` reports
(the CDE loss, CRPS, NLL and PIT statistics, with the median as the point
estimate), the seconds to fit and to score, and the peak memory: the GPU's
for the case, or the worker process's so far on a CPU.

``--against`` judges a change of a pin. It runs that commit too, each side in
its own environment from its own ``uv.lock`` (``uv run --project
<checkout> --locked``), the two sides taking turns model by model. For each
model and dataset it then prints the median over the seeds of each side's
CRPS, the change of the CRPS, NLL and CDE loss, the largest change of a
density relative to its row's peak, and the ratio of the seconds. Both sides
run this file; only ``lazy`` and the locked packages differ.

Run it from the repository root, with uv on the path; it needs the GPU of a
CUDA machine for the larger models::

    uv run python benchmarks/accuracy.py --models tabpfn:v3.5-fast \
        --against origin/main --out tabpfn.csv

It prints each side's setup first, then a row per case as it finishes, and
writes every case of both sides to ``--out``.
"""

import argparse
import json
import os
import pathlib
import resource
import shutil
import subprocess
import tempfile
import time
from typing import Any

import _common
import numpy as np
import pandas as pd

import lazy
from lazy import datasets

ROOT = pathlib.Path(__file__).resolve().parent.parent

DATASETS = (
    "concrete",
    "energy",
    "yacht",
    "insurance",
    "kin8nm",
    "wine_quality",
    "ames_housing",
    "bike_sharing",
    "california_housing",
    "kings_county",
    "diamonds",
    "protein",
)
"""lazy's general regression tables, small to large. year, DC1, PLAsTiCC,
MulTaBench and the generated chirp are left out: too large, or the subject of
their own benchmarks."""

MODELS = (
    "tabpfn:v3.5",
    "tabicl:v2",
    "tabfm:v1.0",
    "limix:v2",
    "kumo:v1-large",
    "causilo:v1.5",
    "seldon:seldon",
)
"""Each backend at its default version."""


def _split(
    X: pd.DataFrame, y: np.ndarray, seed: int, n_train: int, n_test: int
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """The training and test rows of one dataset for one seed.

    Args:
        X: The dataset's features.
        y: Its targets, shape (n,).
        seed: The seed of the draw.
        n_train: The most training rows.
        n_test: The most test rows.

    Returns:
        The training features and targets, then the test ones, each in the
        order drawn.
    """
    rows = np.random.default_rng(seed).permutation(len(X))
    train = min(n_train, int(0.7 * len(X)))
    test = rows[train : train + min(n_test, len(X) - train)]
    return X.iloc[rows[:train]], y[rows[:train]], X.iloc[test], y[test]


def _worker(args: argparse.Namespace) -> None:
    """Runs one model on every dataset and seed, in this side's checkout.

    Writes the setup and a row per case to ``args.results`` as JSON lines,
    and each case's densities and grid edges to ``args.densities``.
    """
    import torch  # noqa: PLC0415 - every backend's extra installs it.

    backend, version = args.worker.split(":")
    gpu = args.device != "cpu" and torch.cuda.is_available()
    device = (
        ("cuda" if args.device == "auto" else args.device) if gpu else "cpu"
    )
    with args.results.open("a") as results:
        results.write(json.dumps({"setup": _common.setup(backend)}) + "\n")
    for name in args.datasets:
        dataset = datasets.load_dataset(name, data_home=args.data_home)
        X_all = _common.tabular(pd.DataFrame(dataset.X), dataset.modalities)
        y_all = np.asarray(dataset.y, dtype=float)
        for seed in range(args.seeds):
            X, y, X_test, y_test = _split(
                X_all, y_all, seed, args.n_train, args.n_test
            )
            model = lazy.LazyModel(
                backend, version=version, device=args.device, random_state=0
            )
            if gpu:
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            model.fit(X, y)
            fitted = time.perf_counter()
            table = model.evaluate(X_test, y_test, method="median")
            scored = time.perf_counter()
            if gpu:
                peak = torch.cuda.max_memory_allocated(device) / 2**20
            else:  # The process's peak so far, which Linux gives in KiB.
                peak = (
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**10
                )
            row = {
                "model": args.worker,
                "dataset": name,
                "seed": seed,
                "n_train": len(X),
                "n_test": len(X_test),
                **table.select_dtypes("number").iloc[0].to_dict(),
                "fit_s": fitted - start,
                "score_s": scored - fitted,
                "device": device,
                "peak_mib": peak,
            }
            np.savez(
                args.densities / f"{name}-{seed}.npz",
                pdfs=model.predict_proba(X_test),
                edges=model.grid.edges,
            )
            with args.results.open("a") as results:
                results.write(json.dumps(row) + "\n")
            short = ("model", "dataset", "seed", "crps", "nll", "fit_s")
            print({key: row[key] for key in short}, flush=True)


def _run_side(
    tree: pathlib.Path,
    model: str,
    out: pathlib.Path,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """Runs one model in one checkout's locked environment.

    Args:
        tree: The checkout.
        model: The ``backend:version``.
        out: The folder for this side's results and densities.
        args: The parsed command line.

    Returns:
        The rows of the cases, the first holding the setup.
    """
    extra = lazy.ESTIMATORS[model.partition(":")[0]].extra
    out.mkdir(parents=True, exist_ok=True)
    command = [
        "uv", "run", "--project", str(tree), "--locked",
        "--extra", extra,
        "python", __file__, "--worker", model,
        "--results", str(out / "results.jsonl"),
        "--densities", str(out),
        "--seeds", str(args.seeds),
        "--n-train", str(args.n_train),
        "--n-test", str(args.n_test),
        "--device", args.device,
        *(["--data-home", args.data_home] if args.data_home else []),
        *args.datasets,
    ]  # fmt: skip
    # The driver may itself run under uv; the worker takes the side's own.
    environment = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    # From the side's checkout, so that the setup records its commit.
    subprocess.run(command, check=True, env=environment, cwd=tree)
    lines = (out / "results.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def _density_change(base: pathlib.Path, head: pathlib.Path) -> float:
    """The largest change of a density, relative to its row's peak.

    Returns:
        ``max |head - base| / max(base)`` over the rows, or NaN when the
        two sides' grids differ.
    """
    with np.load(base) as b, np.load(head) as h:
        if not np.array_equal(b["edges"], h["edges"]):
            return float("nan")
        change = np.abs(h["pdfs"] - b["pdfs"]).max(axis=1)
        return float((change / b["pdfs"].max(axis=1)).max())


def _max(values: pd.Series) -> float:
    """The largest value, NaN if any is: a grid that changed stays visible."""
    return values.max(skipna=False)


def _compare(rows: pd.DataFrame, out: pathlib.Path) -> pd.DataFrame:
    """Each dataset's change from the base to the head, for one model.

    Args:
        rows: Both sides' cases of the model, with a ``side`` column.
        out: The folder holding each side's densities of the model.

    Returns:
        One row per dataset: the median over the seeds of each side's CRPS,
        of the change of the CRPS (percent), NLL and CDE loss, and of the
        ratio of the seconds, and the largest change of a density over the
        seeds.
    """
    base = rows[rows.side == "base"].set_index(["dataset", "seed"])
    head = rows[rows.side == "head"].set_index(["dataset", "seed"])
    total = (head.fit_s + head.score_s) / (base.fit_s + base.score_s)
    changes = pd.DataFrame(
        {
            "crps_base": base.crps,
            "crps_head": head.crps,
            "crps_change_pct": 100 * (head.crps - base.crps) / base.crps,
            "nll_change": head.nll - base.nll,
            "cde_loss_change": head.cde_loss - base.cde_loss,
            "seconds_ratio": total,
        }
    )
    changes["density_change"] = [
        _density_change(
            out / "base" / f"{name}-{seed}.npz",
            out / "head" / f"{name}-{seed}.npz",
        )
        for name, seed in changes.index
    ]
    how = dict.fromkeys(changes, "median") | {"density_change": _max}
    summary = changes.groupby(level="dataset", sort=False).agg(how)
    return summary.reset_index()


def main() -> None:
    """Runs the benchmark; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--against", help="a commit to compare with")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--n-train", type=int, default=1024)
    parser.add_argument("--n-test", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-home", default=None)
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--results", type=pathlib.Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--densities", type=pathlib.Path, help=argparse.SUPPRESS
    )
    parser.add_argument("datasets", nargs="*", default=DATASETS)
    args = parser.parse_args()
    if args.worker:
        _worker(args)
        return
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    for model in args.models:
        if model.count(":") != 1:
            parser.error(f"--models takes backend:version, not {model!r}")
    cases, summaries = [], []
    with (
        tempfile.TemporaryDirectory() as scratch,
        _common.checkouts(ROOT, args.against, pathlib.Path(scratch)) as trees,
    ):
        # Models of one backend run together, so the environment of each
        # side syncs its extra once for them.
        models = sorted(args.models, key=lambda model: model.partition(":")[0])
        for i, model in enumerate(models):
            out = pathlib.Path(scratch) / model
            model_cases = []
            # Alternate which side goes first, so neither always runs warm.
            order = list(trees.items())
            for side, tree in reversed(order) if i % 2 else order:
                setup, *rows = _run_side(tree, model, out / side, args)
                print(side, json.dumps(setup), flush=True)
                model_cases += [{"side": side, **row} for row in rows]
            cases += model_cases
            if args.against:
                summary = _compare(pd.DataFrame(model_cases), out)
                summary.insert(0, "model", model)
                print(summary.to_string(index=False), flush=True)
                summaries.append(summary)
            shutil.rmtree(out)  # The densities take ~10 MB a case.
            # After each model, so that a later failure keeps these.
            if args.out:
                pd.DataFrame(cases).to_csv(args.out, index=False)
                if summaries:
                    path = args.out.with_name(args.out.stem + "_changes.csv")
                    pd.concat(summaries).to_csv(path, index=False)


if __name__ == "__main__":
    main()
