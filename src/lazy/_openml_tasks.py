# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""OpenML tasks: datasets with splits that OpenML fixes.

An OpenML task names a dataset, its target and a split file that assigns
each row to the training or test rows of each fold of each repeat. The
suites that lazy loads, TabArena (``_tabarena``) and OpenML-CTR23
(``_ctr23``), are tables of :class:`Task`; :func:`split` reads a split file.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import pathlib
from typing import Literal

import numpy as np
import pandas as pd

from lazy import _typing
from lazy.models import _ensemble

__all__ = ["Task", "check", "split"]


@dataclasses.dataclass(frozen=True)
class Task:
    """An OpenML task: a dataset, its target and its fixed splits.

    Attributes:
        task_id: The OpenML task, which fixes the splits.
        data_id: The OpenML dataset the task reads.
        target: The target column.
        n_rows: The number of rows.
        n_features: The number of feature columns, the target excluded.
        description: What the dataset is, in one line.
        license: The license of the dataset.
        sha256: The SHA-256 checksum of the split file, as hex.
        size: The size of the split file in bytes.
        folds: The folds of each repeat of the splits.
        repeats: The repeats of the splits that the suite uses, the first
            of those the split file holds.
        parser: The ARFF parser for the dataset, as on
            :func:`lazy.datasets.load_dataset`'s OpenML entries:
            ``"liac-arff"`` for a dataset with integer-valued nominal
            columns, ``"auto"`` otherwise.
        ordered: The columns of categories with a natural order, each
            mapped to its categories in that order, as on
            :func:`lazy.datasets.load_dataset`'s OpenML entries.
        task: ``"regression"`` or ``"classification"``.
        n_classes: Number of classes for ``"classification"``, else ``None``.
    """

    task_id: int
    data_id: int
    target: str
    n_rows: int
    n_features: int
    description: str
    license: str
    sha256: str
    size: int
    folds: int
    repeats: int
    parser: Literal["auto", "liac-arff"] = "auto"
    ordered: Mapping[str, tuple[str, ...]] = dataclasses.field(
        default_factory=dict
    )
    task: Literal["regression", "classification"] = "regression"
    n_classes: int | None = None

    @property
    def filename(self) -> str:
        """The split file's name, as OpenML publishes it."""
        return f"Task_{self.task_id}_splits.arff"

    @property
    def url(self) -> str:
        """Where OpenML publishes the split file."""
        return (
            f"https://api.openml.org/api_splits/get/{self.task_id}/"
            + self.filename
        )

    @property
    def n_splits(self) -> int:
        """The splits the suite uses: each fold of each repeat."""
        return self.folds * self.repeats


def check(task: Task, fold: object) -> None:
    """Checks a split's option.

    Raises:
        ValueError: If ``fold`` is not an integer from 0 to
            ``task.n_splits - 1``.
    """
    if not _ensemble.is_integer(fold) or not 0 <= fold < task.n_splits:
        raise ValueError(
            f"fold must be an integer from 0 to {task.n_splits - 1}, the"
            f" splits of this task: {fold=}"
        )


def split(
    path: pathlib.Path, task: Task, n_rows: int, fold: int
) -> tuple[_typing.IntArray, _typing.IntArray]:
    """Split ``fold`` of a task, as row positions.

    Split ``fold`` is fold ``fold % task.folds`` of repeat
    ``fold // task.folds`` of the task's splits.

    Args:
        path: The task's split file.
        task: The task.
        n_rows: The rows of the task's dataset, as loaded.
        fold: The split, from 0 to ``task.n_splits - 1``.

    Returns:
        The sorted positions of the training rows and of the test rows.

    Raises:
        OSError: If the file's training and test rows do not cover every
            row of the dataset exactly once.
    """
    repeat, k = divmod(fold, task.folds)
    rows = _read(path)
    rows = rows[(rows["repeat"] == repeat) & (rows["fold"] == k)]
    train = np.sort(rows.loc[rows["type"] == "TRAIN", "rowid"].to_numpy())
    test = np.sort(rows.loc[rows["type"] == "TEST", "rowid"].to_numpy())
    covered = np.sort(np.concatenate([train, test]))
    if not np.array_equal(covered, np.arange(n_rows)):
        raise OSError(
            f"{path} does not split the {n_rows} rows of its dataset into"
            f" training and test rows in fold {fold}"
        )
    return train, test


def _read(path: pathlib.Path) -> pd.DataFrame:
    """The rows of a split file: ``type``, ``rowid``, ``repeat``, ``fold``."""
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip().lower() == "@data":
                break
        return pd.read_csv(
            stream,
            header=None,
            names=["type", "rowid", "repeat", "fold"],
            dtype={
                "type": "category",
                "rowid": "int64",
                "repeat": "int8",
                "fold": "int8",
            },
        )
