# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""TabArena's regression tasks: their pins and their splits.

TabArena (Erickson et al. 2025, arXiv:2506.16791) is a living benchmark of
tabular models. Its v0.1 suite is OpenML study 457, of which 13 tasks are
regression. Each task fixes its splits on OpenML, in a file that assigns
every row to the training or test rows of each fold of each repeat: 3 folds,
repeated 10 times. TabArena uses the first 10 repeats of a task under 2,500
rows and the first 3 otherwise. :data:`TASKS` pins the 13 tasks, with the
size and the repeats that TabArena's curated metadata states.
:func:`lazy.datasets.load_dataset` loads their data from OpenML; this module
holds what is TabArena's own.
"""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Literal

import numpy as np
import pandas as pd

from lazy import _typing

__all__ = ["FOLDS", "SHA256", "SIZES", "TASKS", "Task", "check", "split"]

FOLDS = 3
"""The folds of each repeat of a task's splits."""


@dataclasses.dataclass(frozen=True)
class Task:
    """One of TabArena's regression tasks.

    Attributes:
        task_id: The OpenML task, which fixes the splits.
        data_id: The OpenML dataset the task reads.
        target: The target column.
        n_rows: The number of rows.
        n_features: The number of feature columns, the target excluded.
        repeats: How many repeats of the splits TabArena uses.
        description: What the dataset is, in one line.
        license: The license TabArena's metadata states.
        sha256: The SHA-256 checksum of the split file, as hex.
        size: The size of the split file in bytes.
        parser: The ARFF parser for the dataset, as on
            :func:`lazy.datasets.load_dataset`'s OpenML entries:
            ``"liac-arff"`` for a dataset with integer-valued nominal
            columns, ``"auto"`` otherwise.
    """

    task_id: int
    data_id: int
    target: str
    n_rows: int
    n_features: int
    repeats: int
    description: str
    license: str
    sha256: str
    size: int
    parser: Literal["auto", "liac-arff"] = "auto"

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
        """The splits TabArena uses: 3 folds of each repeat."""
        return FOLDS * self.repeats


# Read from TabArena's curated metadata at autogluon/tabarena ec893f4
# (curated_tabarena_dataset_metadata.csv) and checked against each task's
# OpenML record; the checksums and sizes are those of the split files.
TASKS: dict[str, Task] = {
    "airfoil_self_noise": Task(
        task_id=363612,
        data_id=46904,
        target="scaled-sound-pressure",
        n_rows=1_503,
        n_features=5,
        repeats=10,
        description="Sound pressure of NACA airfoils in a wind tunnel",
        license="CC BY 4.0",
        sha256=(
            "266eb71df63f999f5eb67967aa347932d51dba412e2a7930f09c1233829a450a"
        ),
        size=628_167,
        parser="liac-arff",
    ),
    "used_fiat_500": Task(
        task_id=363615,
        data_id=46907,
        target="price",
        n_rows=1_538,
        n_features=7,
        repeats=10,
        description="Prices of used Fiat 500 cars in Italy",
        license="CC0",
        sha256=(
            "b32663476ec1c81af3acd74ca0a7da597d660ad28cbabb14a12dbaeeeed86539"
        ),
        size=643_581,
    ),
    "concrete_compressive_strength": Task(
        task_id=363625,
        data_id=46917,
        target="ConcreteCompressiveStrength",
        n_rows=1_030,
        n_features=8,
        repeats=10,
        description="Compressive strength of concrete from its mixture and age",
        license="CC BY 4.0",
        sha256=(
            "3f3a17de4d19bade7466313cd803f7a0f6c750dc9d54e4e77d183846b4b70a0f"
        ),
        size=420_058,
    ),
    "diamonds": Task(
        task_id=363631,
        data_id=46923,
        target="price",
        n_rows=53_940,
        n_features=9,
        repeats=3,
        description="Prices of round-cut diamonds, from ggplot2",
        license="MIT",
        sha256=(
            "1c6787392a313464d7715581f6edf94457b631cca24d37e7188edcf66f424853"
        ),
        size=25_018_637,
    ),
    "food_delivery_time": Task(
        task_id=363672,
        data_id=46928,
        target="Time_taken(min)",
        n_rows=45_451,
        n_features=9,
        repeats=3,
        description="Times taken to deliver food orders in India",
        license="DbCL v1.0",
        sha256=(
            "7be430ab221f2b7e5bacf3ab91b2a48cd7d3722295b9315927e63ac6b5eeb285"
        ),
        size=21_028_817,
    ),
    "healthcare_insurance_expenses": Task(
        task_id=363675,
        data_id=46931,
        target="charges",
        n_rows=1_338,
        n_features=6,
        repeats=10,
        description="Medical insurance charges of US individuals",
        license="DbCL v1.0",
        sha256=(
            "494617797a4398f3051f302e9f690df8fb4b349b48958c4d417eda15414fd88b"
        ),
        size=555_578,
    ),
    "houses": Task(
        task_id=363678,
        data_id=46934,
        target="LnMedianHouseValue",
        n_rows=20_640,
        n_features=8,
        repeats=3,
        description="Log median house values of California block groups",
        license="Public",
        sha256=(
            "94cd663542680058406a14b6485788844f2782ef19614aa734efdad98e172e04"
        ),
        size=9_367_635,
    ),
    "miami_housing": Task(
        task_id=363686,
        data_id=46942,
        target="SALE_PRC",
        n_rows=13_776,
        n_features=15,
        repeats=3,
        description="Sale prices of single-family homes in Miami, 2016",
        license="CC BY-NC-SA",
        sha256=(
            "ff6cf25f064b9c28fdfca54243668af27463a0f4599bf706312a3c341f7fd7d1"
        ),
        size=6_141_562,
        parser="liac-arff",
    ),
    "physiochemical_protein": Task(
        task_id=363693,
        data_id=46949,
        target="ResidualSize",
        n_rows=45_730,
        n_features=9,
        repeats=3,
        description="Deviation of protein tertiary structures, from CASP 5-9",
        license="CC BY 4.0",
        sha256=(
            "8a404621daffccdca9198dbc2b6bdedb081b175f42d1d0a6c9448d58c7487ac8"
        ),
        size=21_159_951,
    ),
    "qsar_tid_11": Task(
        task_id=363697,
        data_id=46953,
        target="MEDIAN_PXC50",
        n_rows=5_742,
        n_features=1_024,
        repeats=3,
        description="Bioactivity of molecules against one target, from ChEMBL",
        license="Public",
        sha256=(
            "a9c2076eea9f13339491dcff3f4587b4907ff67fcb2af089d8801aaa14404057"
        ),
        size=2_493_320,
    ),
    "qsar_fish_toxicity": Task(
        task_id=363698,
        data_id=46954,
        target="LC50",
        n_rows=907,
        n_features=6,
        repeats=10,
        description="Acute toxicity of chemicals to fathead minnows",
        license="CC BY 4.0",
        sha256=(
            "19be9685c74a063bd93423cf5dd5f5ef8243bb1965de6c6c56694dbaa9f4a0ed"
        ),
        size=368_717,
    ),
    "superconductivity": Task(
        task_id=363705,
        data_id=46961,
        target="critical_temp",
        n_rows=21_263,
        n_features=81,
        repeats=3,
        description="Critical temperatures of superconductors",
        license="CC BY 4.0",
        sha256=(
            "6999c31011f7044479c4aae7c386f1ea42cd08936a85ca217aaae53a03ab8491"
        ),
        size=9_660_456,
    ),
    "wine_quality": Task(
        task_id=363708,
        data_id=46964,
        target="median_wine_quality",
        n_rows=6_497,
        n_features=12,
        repeats=3,
        description="Quality scores of red and white Portuguese wines",
        license="CC BY 4.0",
        sha256=(
            "a8d15a50fd2a7cfaf13bbe54ee2f91211a3a1406d9afb4e6642df68243250c15"
        ),
        size=2_825_521,
    ),
}
"""TabArena's 13 regression tasks, by the name lazy gives them."""

SHA256 = {task.filename: task.sha256 for task in TASKS.values()}
"""The SHA-256 checksum of each split file, as hex."""
SIZES = {task.filename: task.size for task in TASKS.values()}
"""The size in bytes of each split file."""


def check(task: Task, fold: object) -> None:
    """Checks a split's option.

    Raises:
        ValueError: If ``fold`` is not an integer from 0 to
            ``task.n_splits - 1``.
    """
    if (
        isinstance(fold, bool)
        or not isinstance(fold, (int, np.integer))
        or not 0 <= fold < task.n_splits
    ):
        raise ValueError(
            f"fold must be an integer from 0 to {task.n_splits - 1}, the"
            f" splits TabArena uses for this task: {fold=}"
        )


def split(
    path: pathlib.Path, task: Task, fold: int
) -> tuple[_typing.IntArray, _typing.IntArray]:
    """TabArena's split ``fold`` of a task, as row positions.

    Split ``fold`` is fold ``fold % 3`` of repeat ``fold // 3`` of the
    task's OpenML splits, as TabArena numbers them.

    Args:
        path: The task's split file.
        task: The task.
        fold: The split, from 0 to ``task.n_splits - 1``.

    Returns:
        The sorted positions of the training rows and of the test rows.

    Raises:
        OSError: If the file's training and test rows do not cover every
            row of the dataset exactly once.
    """
    repeat, k = divmod(fold, FOLDS)
    rows = _read(path)
    rows = rows[(rows["repeat"] == repeat) & (rows["fold"] == k)]
    train = np.sort(rows.loc[rows["type"] == "TRAIN", "rowid"].to_numpy())
    test = np.sort(rows.loc[rows["type"] == "TEST", "rowid"].to_numpy())
    covered = np.sort(np.concatenate([train, test]))
    if not np.array_equal(covered, np.arange(task.n_rows)):
        raise OSError(
            f"{path} does not split the {task.n_rows} rows of task"
            f" {task.task_id} into training and test rows in fold {fold}"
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
            dtype={"type": str, "rowid": np.int64},
        )
