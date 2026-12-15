# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""What the benchmarks of a backend share.

:func:`setup` records what a run ran on, as "Measurements" in CLAUDE.md
asks; :func:`sample`, :func:`draw`, :func:`tabular` and :func:`days` prepare
the rows, :func:`score` scores a fitted model from one prediction, and
:func:`peak_memory` measures the peak memory of a block. The benchmarks
import this module from their own folder::

    import _common

    print(_common.setup("tabpfn"))
"""

from collections.abc import Iterator
import contextlib
from importlib import metadata
import os
import pathlib
import platform
import subprocess
from typing import Any

import numpy as np
import pandas as pd

import lazy
from lazy import metrics

_PACKAGES = (
    "lazy-tfm",
    "torch",
    "numpy",
    "pandas",
    "scikit-learn",
    "pyarrow",
    # The packages of the encoders extra and TiRex's.
    "transformers",
    "chronos-forecasting",
    "timm",
    "timesfm",
    "tirex-ts",
    # The packages of the limix extra, whose backend has no upstream
    # package of its own.
    "einops",
    "kditransform",
)
_THREADS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)


def setup(*backends: str) -> dict[str, str]:
    """The commit, machine, GPU, threads and versions of a run.

    Args:
        *backends: The registered backends the run fits, whose upstream
            packages' versions are recorded too.

    Returns:
        Each fact as text, by name.
    """
    import torch  # noqa: PLC0415 - every backend's extra installs it.

    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        capture_output=True,
        text=True,
        check=False,
        cwd=pathlib.Path(__file__).parent,
    ).stdout.strip()
    cuda = torch.cuda.is_available()
    gpu = torch.cuda.get_device_name() if cuda else "none"
    gpu_memory = torch.cuda.get_device_properties(0).total_memory if cuda else 0
    distributions = metadata.packages_distributions()
    upstream = []
    for backend in backends:
        module = lazy.ESTIMATORS[backend].upstream_package
        upstream += distributions.get(module, [])
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return {
        "commit": commit,
        "machine": _cpu(),
        "ram_gib": f"{ram / 2**30:.1f}",
        "gpu": gpu,
        "gpu_memory_gib": f"{gpu_memory / 2**30:.1f}",
        "cuda": str(torch.version.cuda),
        "cpus": str(os.cpu_count()),
        "torch_threads": str(torch.get_num_threads()),
        **{name: os.environ.get(name, "unset") for name in _THREADS},
        "python": platform.python_version(),
        **{name: _version(name) for name in (*_PACKAGES, *upstream)},
    }


def sample(
    X: pd.DataFrame, y: np.ndarray, n: int | None, seed: int
) -> tuple[pd.DataFrame, np.ndarray]:
    """At most ``n`` rows, drawn with ``seed``, in their original order.

    Args:
        X: The features.
        y: The targets.
        n: The most rows to keep; ``None`` keeps them all.
        seed: The seed of the draw.

    Returns:
        The rows kept, and their targets as float64.
    """
    y = np.asarray(y, dtype=float)
    rows = draw(len(X), n, seed)
    return X.iloc[rows], y[rows]


def draw(n_rows: int, n: int | None, seed: int) -> np.ndarray:
    """The positions of at most ``n`` of ``n_rows`` rows, drawn with ``seed``.

    Args:
        n_rows: The number of rows.
        n: The most rows to keep; ``None`` keeps them all.
        seed: The seed of the draw.

    Returns:
        The positions kept, sorted, shape (min(n, n_rows),).
    """
    if n is None or n >= n_rows:
        return np.arange(n_rows)
    return np.sort(np.random.default_rng(seed).permutation(n_rows)[:n])


def score(model: Any, X: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    """The CRPS, CDE loss, NLL and RMSE of the mean, from one prediction.

    Args:
        model: A fitted model, or a pipeline that ends in one.
        X: The test features.
        y: Their targets, shape (n,).

    Returns:
        The mean CRPS, CDE loss and NLL over the rows, and the RMSE of the
        mean of each row's distribution, all on the model's default grid.
    """
    grid = getattr(model, "_final_estimator", model).grid_
    pdfs = model.predict_proba(X)
    cde, _, crps, nll = metrics.per_object_metrics(y, grid, pdfs)
    mean = metrics.grid_point_estimate(grid, pdfs, "mean")
    return {
        "crps": float(np.mean(crps)),
        "cde_loss": float(np.mean(cde)),
        "nll": float(np.mean(nll)),
        "rmse": float(np.sqrt(np.mean((mean - y) ** 2))),
    }


def tabular(X: pd.DataFrame, modalities: dict[str, str]) -> pd.DataFrame:
    """The columns of numbers, categories and dates, dates as days.

    Args:
        X: A dataset's features.
        modalities: Its columns of text, images or series, by name, which
            are dropped.

    Returns:
        The other columns of numbers, categories and dates.
    """
    keep = [
        column
        for column in X
        if column not in modalities
        and (
            isinstance(X[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_numeric_dtype(X[column])
            or pd.api.types.is_datetime64_any_dtype(X[column])
        )
    ]
    return days(X[keep])


@contextlib.contextmanager
def peak_memory() -> Iterator[dict[str, float]]:
    """Measures the peak memory of the block it runs.

    The process's peak resident memory is reset where Linux allows it
    (``/proc/self/clear_refs``), and torch's peak of GPU memory always.

    Yields:
        A dict that, once the block ends, even by an error, holds the peak
        resident memory of the process (``"peak_rss_mib"``) and the peaks
        of GPU memory that torch allocated and reserved
        (``"peak_gpu_mib"``, ``"peak_gpu_reserved_mib"``) during the
        block, in MiB; ``NaN`` where not measured.
    """
    import torch  # noqa: PLC0415 - every backend's extra installs it.

    try:
        pathlib.Path("/proc/self/clear_refs").write_text("5")
        rss = True
    except OSError:
        rss = False
    cuda = torch.cuda.is_available()
    if cuda:
        # What an earlier block left in torch's cache is not this block's.
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    found: dict[str, float] = {}
    try:
        yield found
    finally:
        found["peak_rss_mib"] = _peak_rss_kib() / 2**10 if rss else np.nan
        found["peak_gpu_mib"] = (
            torch.cuda.max_memory_allocated() / 2**20 if cuda else np.nan
        )
        found["peak_gpu_reserved_mib"] = (
            torch.cuda.max_memory_reserved() / 2**20 if cuda else np.nan
        )


@contextlib.contextmanager
def checkouts(
    root: pathlib.Path, against: str | None, scratch: pathlib.Path
) -> Iterator[dict[str, pathlib.Path]]:
    """The checkouts a benchmark compares, by side.

    Args:
        root: This checkout, the ``"head"`` side.
        against: Another commit, checked out as the ``"base"`` side for the
            duration; ``None`` for the head alone.
        scratch: The folder to check the base out in.

    Yields:
        ``{"base": ..., "head": root}``, or ``{"head": root}`` alone.
    """
    if against is None:
        yield {"head": root}
        return
    base = scratch / "base"
    add = ["worktree", "add", "--detach", str(base), against]
    subprocess.run(["git", *add], check=True, cwd=root)
    try:
        yield {"base": base, "head": root}
    finally:
        # Not checked, so a failed removal cannot hide the real error; git
        # prunes the record once the directory is gone.
        remove = ["worktree", "remove", "--force", str(base)]
        subprocess.run(["git", *remove], check=False, cwd=root)


def days(X: pd.DataFrame) -> pd.DataFrame:
    """The table with each date column as days since 1970."""
    X = X.copy()
    for column in X:
        if pd.api.types.is_datetime64_any_dtype(X[column]):
            X[column] = (X[column] - pd.Timestamp(0)).dt.total_seconds() / 86400
    return X


def _cpu() -> str:
    """The processor's model name, where Linux gives one."""
    try:
        with open("/proc/cpuinfo", encoding="ascii") as info:
            for line in info:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _peak_rss_kib() -> float:
    """The process's peak resident memory since its reset, in KiB."""
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmHWM:"):
                return float(line.split()[1])
    return np.nan


def _version(name: str) -> str:
    """A package's installed version, or ``"absent"``."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "absent"
