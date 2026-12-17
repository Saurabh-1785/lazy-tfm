# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Built-in datasets: photo-z catalogs, and a toy curve to fill in.

The library is general purpose -- every estimator takes whatever tabular
features you hand it -- but a photo-z method is hard to judge without a shared
benchmark, so the LSST DESC PZ Data Challenge catalog (DC1, Schmidt et al.
2020) is available as a one-liner::

    from lazy import datasets

    catalog = datasets.fetch_dc1()      # train and test, concatenated
    X = catalog.features("mag-color")   # the tabular view a model sees

One call loads the data. The challenge's own split is one flag away, for
reproducing its numbers::

    train, test = datasets.fetch_dc1(split=True)

Neither split is a realistic training set: DC1 hands every training galaxy a
redshift, and real spectroscopic samples are bright, incomplete, and cut in
redshift by which features fall in the observed window.
:func:`fetch_dc1_biased` builds that case. It merges both files, reshuffles
them, and cuts the merged catalog into a training set a HSC-like campaign
would plausibly have produced and a hold-out that is distributed like the
catalog::

    split = datasets.fetch_dc1_biased()
    split.biased        # 35,011 galaxies the selection function kept
    split.calibration   # 10,000 representative galaxies, to repair the model
    split.test          # 19,383 representative galaxies, to score on

The selection function itself lives in :mod:`lazy.selection`; it acts on any
photometry, so a catalog of your own can be biased the same way.

The two files total about 1 GB. They are downloaded once from Zenodo record
10975874, checksummed, and cached under :func:`data_home`, which gives the
default folder and how the ``LAZY_DATA_HOME`` environment variable or the
``data_home`` argument overrides it.
Nothing is re-downloaded if the cached file is already there and intact.
Each download is logged at level INFO to the ``lazy.datasets`` logger.

DC1 is Buzzard v1.0 photometry: ``ugrizy`` magnitudes at LSST ten-year depth,
``i < 25.3``, ``0 < z < 2``, 43,486 training and 390,990 test galaxies. Each
file also carries the challenge's ``trainZ`` baseline PDFs, in which every
galaxy is assigned the same training-set N(z); :func:`load_trainz` returns
them, and they are the reference a real estimator has to beat.

Feature construction lives here because these recipes are photometry-specific,
not general tabular engineering -- but they act on a plain
:class:`~pandas.DataFrame`, so a catalog assembled outside this module goes
through the same code, either via :meth:`Catalog.from_frame` or by calling
:func:`build_features` on the frame directly.

For trying a model on something other than photometry, :func:`load_dataset`
loads a regression or classification dataset by name -- DC1, OpenML datasets
pinned to their ids, TabArena's 51 tasks, OpenML-CTR23's 35 tasks,
MulTaBench's 80 tables with text or images, PLAsTiCC's light curves
(``"plasticc_ddf"`` and ``"plasticc_ddf_classes"``), or ``"chirp"``, a
one-feature toy curve with chunks cut out, generated on the spot --
downloading it once and caching it under :func:`data_home`, and
:func:`list_datasets` lists them without downloading anything::

    X, y = datasets.load_dataset("california_housing", return_X_y=True)

DC1 and the chirp come with a train/test split of their own, one flag away::

    X_train, X_test, y_train, y_test = datasets.load_dataset(
        "chirp", split=True, return_X_y=True, random_state=0
    )
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import functools
import hashlib
import io
import itertools
import logging
import os
import pathlib
import time
import types
import typing
from typing import Any, Literal, TypeAlias
import urllib.request
import zipfile

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import datasets as sklearn_datasets

from lazy import _ctr23
from lazy import _home
from lazy import _inputs
from lazy import _multabench
from lazy import _openml_tasks
from lazy import _plasticc
from lazy import _tabarena
from lazy import _typing
from lazy import _warnings
from lazy import grid as grid_lib
from lazy import selection
from lazy._home import data_home  # noqa: GS001 - re-exports the public name.

__all__ = [
    "BANDS",
    "DC1_GRID",
    "FEATURE_MODES",
    "Catalog",
    "Dataset",
    "SelectionSplit",
    "build_features",
    "data_home",
    "fetch_dc1",
    "fetch_dc1_biased",
    "fetch_hsc_grid",
    "list_datasets",
    "load_dataset",
    "load_trainz",
    "make_selection_split",
]

_LOG = logging.getLogger(__name__)

DC1_GRID = grid_lib.Grid.linear(0.0, 2.0, 200, normalization="trapezoid")
"""The LSST DESC PZ Data Challenge output format, 200 bins of width 0.01 over
``0 < z < 2``. The published DC1 numbers are on this grid; pass it as ``y_grid``
to reproduce them.
"""

BANDS = ("U", "G", "R", "I", "Z", "Y")
"""The six LSST bands of DC1's photometry, which name its magnitude columns."""
MAG_COLUMNS = BANDS
ERR_COLUMNS = tuple(f"{band}ERR" for band in BANDS)
RAW_COLUMNS = MAG_COLUMNS + ERR_COLUMNS

FeatureMode: TypeAlias = Literal["mag", "mag-color", "all"]

FEATURE_MODES: dict[str, str] = {
    "mag": "the magnitudes and their errors",
    "mag-color": (
        "the reference magnitude and the adjacent colours, with errors in"
        " quadrature"
    ),
    "all": "every magnitude, every colour, and all their errors",
}
"""Feature mode -> one-line description, for help text and documentation."""

# The suites of OpenML tasks, which fix their own splits.
_SUITES = (_tabarena, _ctr23)
_OPENML_TASKS = list(
    itertools.chain.from_iterable(suite.TASKS.values() for suite in _SUITES)
)

_DC1_RECORD = 10975874
_ZENODO = f"https://zenodo.org/records/{_DC1_RECORD}/files"
_FILES = {"train": "trainz_train.npz", "test": "trainz_test.npz"}
_CAT_KEYS = {"train": "train_cat", "test": "test_cat"}
_CDE_KEYS = {"train": "cde_train", "test": "cde_test"}
# The HSC spectroscopic success grid that drives the selection, taken from the
# DESC repository the port in `lazy.selection` was written against, pinned to
# the commit it was read from.
_RAIL = (
    "https://raw.githubusercontent.com/LSSTDESC/rail_astro_tools/9c176272"
    "/src/rail/examples_data/creation_data/data"
)
_HSC_FILE = "hsc_ratios_and_specz.hdf5"
_SHA256 = {
    "trainz_train.npz": (
        "fe54d2034c554ec1f675e7d5789fd5ec4564a72d22bc5008fc218003bc6fb6dc"
    ),
    "trainz_test.npz": (
        "a1b1a2b191d0edbcb83b3a5e87cc8f7c2cd0dc5c564a1bb37258f6e1588c98ce"
    ),
    _HSC_FILE: (
        "9621f9e30baeb87c53a2a8e803043f7c598479f93785a3707954e133074328de"
    ),
    **_plasticc.SHA256,
    **{task.filename: task.sha256 for task in _OPENML_TASKS},
}
# Their sizes in bytes: a cached copy of another size is incomplete or
# corrupted, a check cheap enough to make on every load, as hashing the
# 0.35-0.7 GB files is not.
_SIZES = {
    "trainz_train.npz": 352_071_750,
    "trainz_test.npz": 694_374_957,
    _HSC_FILE: 13_823_712,
    **_plasticc.SIZES,
    **{task.filename: task.size for task in _OPENML_TASKS},
}

# Seconds a download may wait on the server before giving up, and the size of
# the pieces it is read in.
_DOWNLOAD_TIMEOUT = 60.0
_CHUNK_BYTES = 1 << 20

N_TRAIN = 35_000
"""The default size of the biased training set, that of the DC1 training file,
as in the paired split the paper reports.
"""
N_CALIBRATION = 10_000
"""The default size of the calibration sample, as in the paper's paired split.
It is taken from the hold-out rather than added to it, so nothing is scored
twice.
"""


@dataclasses.dataclass(frozen=True)
class Catalog:
    """Photometry, truth and identifiers for a catalog of galaxies.

    ``raw`` is the photometry as loaded: one column per band, one
    ``<BAND>ERR`` column per band. :meth:`features` turns it into the columns
    an estimator actually sees.

    Attributes:
        split: A label naming the catalog, carried through to :func:`repr`.
        raw: The photometry, magnitudes and their errors in mag, one row per
            galaxy.
        redshift: The true redshifts, shape (n_galaxies,).
        object_id: Identifiers, shape (n_galaxies,).
        source: For a combined catalog: 0 for rows from the train file, 1
            from test, shape (n_galaxies,); otherwise None.
    """

    split: str
    raw: pd.DataFrame
    redshift: _typing.FloatArray
    object_id: npt.NDArray[Any]
    source: npt.NDArray[np.int8] | None = None

    def __len__(self) -> int:
        return len(self.redshift)

    def __repr__(self) -> str:
        return (
            f"Catalog(split={self.split!r}, n={len(self)}, "
            f"columns={list(self.raw.columns)})"
        )

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        *,
        redshift: str | npt.ArrayLike,
        object_id: str | npt.ArrayLike | None = None,
        split: str = "custom",
    ) -> Catalog:
        """Wraps a catalog you assembled yourself, to treat it like DC1.

        Args:
            frame: Photometry, one column per band and one ``<BAND>ERR``
                column per band, in mag. Columns named by ``redshift`` or
                ``object_id`` are moved out of it rather than left among the
                features.
            redshift: The true redshifts, shape (n_galaxies,), or the name of
                the column holding them.
            object_id: Identifiers, shape (n_galaxies,), or the name of the
                column holding them. Defaults to a row counter.
            split: A label, carried through to :func:`repr` and nothing else.

        Returns:
            The catalog.

        Examples:
            >>> frame = pd.DataFrame(
            ...     {b: [20.0] for b in BANDS}
            ...     | {f"{b}ERR": [0.1] for b in BANDS}
            ... )
            >>> catalog = Catalog.from_frame(
            ...     frame.assign(z=[0.5]), redshift="z"
            ... )
            >>> len(catalog), list(catalog.raw.columns) == list(RAW_COLUMNS)
            (1, True)
        """
        raw = frame.reset_index(drop=True)
        dropped = [
            name for name in (redshift, object_id) if isinstance(name, str)
        ]
        if isinstance(redshift, str):
            z = np.asarray(raw[redshift], dtype=np.float64)
        else:
            z = np.asarray(redshift, dtype=np.float64).ravel()
        if isinstance(object_id, str):
            ids = np.asarray(raw[object_id])
        elif object_id is None:
            ids = np.arange(len(raw), dtype=np.int64)
        else:
            ids = np.asarray(object_id).ravel()
        raw = raw.drop(columns=dropped)
        if len(z) != len(raw) or len(ids) != len(raw):
            raise ValueError(
                f"frame has {len(raw)} rows but redshift has {len(z)} and "
                f"object_id has {len(ids)}"
            )
        return cls(split=split, raw=raw, redshift=z, object_id=ids)

    def take(self, rows: npt.ArrayLike, *, split: str | None = None) -> Catalog:
        """Returns the rows named by ``rows``, as a catalog of their own.

        Args:
            rows: Integer positions, in the order you want them back, or a
                boolean mask of shape (n_galaxies,).
            split: A label for the result; defaults to one naming the parent.

        Returns:
            The subset, with every per-galaxy field taken alike.

        Examples:
            >>> frame = pd.DataFrame(
            ...     {b: [20.0, 21.0] for b in BANDS}
            ...     | {f"{b}ERR": [0.1, 0.2] for b in BANDS}
            ... )
            >>> catalog = Catalog.from_frame(
            ...     frame, redshift=np.array([0.5, 1.5])
            ... )
            >>> subset = catalog.take([1], split="bright")
            >>> len(subset), subset.redshift, subset.split
            (1, array([1.5]), 'bright')
        """
        positions = np.asarray(rows)
        if positions.dtype == bool:
            positions = np.flatnonzero(positions)
        positions = positions.astype(np.int64, copy=False)
        return Catalog(
            split=(
                split
                if split is not None
                else f"{self.split}[{len(positions)}]"
            ),
            raw=self.raw.iloc[positions].reset_index(drop=True),
            redshift=self.redshift[positions],
            object_id=self.object_id[positions],
            source=None if self.source is None else self.source[positions],
        )

    def features(
        self,
        mode: FeatureMode = "mag-color",
        *,
        bands: Sequence[str] = BANDS,
        reference_band: str = "I",
    ) -> pd.DataFrame:
        """Returns the feature view named by ``mode`` of this photometry.

        A thin wrapper over :func:`build_features`; see it for what each mode
        contains and for the arguments.

        Args:
            mode: One of :data:`FEATURE_MODES`.
            bands: Band names in wavelength order.
            reference_band: The single magnitude ``mag-color`` keeps.

        Returns:
            One row per galaxy, float32 columns.
        """
        return build_features(
            self.raw, mode, bands=bands, reference_band=reference_band
        )


def build_features(
    raw: pd.DataFrame,
    mode: FeatureMode = "mag-color",
    *,
    bands: Sequence[str] = BANDS,
    reference_band: str = "I",
) -> pd.DataFrame:
    """Turns raw photometry into the tabular view an estimator sees.

    Which columns you feed a tabular foundation model matters more than most
    hyper-parameters. Colors beat magnitudes, and propagating the magnitude
    errors into color errors beats leaving them as magnitude errors, so the
    default is the reference magnitude plus adjacent colors with matching
    errors.

    Args:
        raw: Photometry with one column per band and one ``<BAND>ERR`` column
            per band, in mag. Any DataFrame will do -- it need not have come
            from :func:`fetch_dc1`.
        mode: One of :data:`FEATURE_MODES`.

            ``mag``
                The magnitudes and their errors, untouched. The honest
                baseline: whatever the model achieves here, it achieved
                without help.
            ``mag-color``
                The reference-band magnitude and its error, the five unique
                adjacent colors (``u-g``, ``g-r``, ``r-i``, ``i-z``,
                ``z-y``), and their errors, each the quadrature sum of the two
                magnitude errors forming the color. The default: same twelve
                numbers as ``mag``, in the representation that carries the
                spectral shape setting the redshift.
            ``all``
                Every magnitude, every one of the fifteen pairwise colors,
                and the errors for all of them -- magnitude errors as given,
                color errors in quadrature. Redundant by construction, and a
                test of whether the model would rather be handed the
                differences than infer them.
        bands: Band names in wavelength order.
        reference_band: The single magnitude ``mag-color`` keeps; one of
            ``bands``.

    Returns:
        One row per input row, under its index, float32 columns in mag,
        names chosen to be
        readable in feature-importance output (``"G-R"``, ``"G-RERR"``, ...).

    Examples:
        >>> raw = pd.DataFrame(
        ...     {b: np.full(3, 20.0) for b in BANDS}
        ...     | {f"{b}ERR": np.full(3, 0.1) for b in BANDS}
        ... )
        >>> columns = list(build_features(raw).columns)
        >>> columns[:6]
        ['I', 'U-G', 'G-R', 'R-I', 'I-Z', 'Z-Y']
        >>> columns[6:]
        ['IERR', 'U-GERR', 'G-RERR', 'R-IERR', 'I-ZERR', 'Z-YERR']
    """
    if mode not in FEATURE_MODES:
        raise ValueError(
            f"unknown feature mode {mode!r}; known: {sorted(FEATURE_MODES)}"
        )
    bands = tuple(bands)
    err_columns = tuple(f"{band}ERR" for band in bands)
    missing = [c for c in (*bands, *err_columns) if c not in raw.columns]
    if missing:
        raise KeyError(f"raw photometry is missing columns: {missing}")
    if reference_band not in bands:
        raise ValueError(
            f"reference_band {reference_band!r} is not one of {bands}"
        )

    mags = raw[list(bands)].to_numpy(dtype=np.float32)
    errs = raw[list(err_columns)].to_numpy(dtype=np.float32)
    index = {band: i for i, band in enumerate(bands)}

    # Every mode is a choice of which magnitudes to keep and which colors to
    # form; the errors follow from that choice, in quadrature for colors.
    keep: tuple[str, ...]
    pairs: tuple[tuple[str, str], ...]
    if mode == "mag":
        keep, pairs = bands, ()
    elif mode == "mag-color":
        keep, pairs = (reference_band,), tuple(itertools.pairwise(bands))
    else:
        keep, pairs = bands, tuple(itertools.combinations(bands, 2))

    out: dict[str, npt.NDArray[np.float32]] = {
        band: mags[:, index[band]] for band in keep
    }
    for first, second in pairs:
        out[f"{first}-{second}"] = (
            mags[:, index[first]] - mags[:, index[second]]
        )
    for band in keep:
        out[f"{band}ERR"] = errs[:, index[band]]
    for first, second in pairs:
        out[f"{first}-{second}ERR"] = np.hypot(
            errs[:, index[first]], errs[:, index[second]]
        )
    return pd.DataFrame(out, index=raw.index)


@typing.overload
def fetch_dc1(
    split: Literal[False] = ...,
    *,
    data_home: str | pathlib.Path | None = ...,
    download_if_missing: bool = ...,
) -> Catalog: ...


@typing.overload
def fetch_dc1(
    split: Literal[True],
    *,
    data_home: str | pathlib.Path | None = ...,
    download_if_missing: bool = ...,
) -> tuple[Catalog, Catalog]: ...


@typing.overload
def fetch_dc1(
    split: bool,
    *,
    data_home: str | pathlib.Path | None = ...,
    download_if_missing: bool = ...,
) -> Catalog | tuple[Catalog, Catalog]: ...


def fetch_dc1(
    split: bool = False,
    *,
    data_home: str | pathlib.Path | None = None,
    download_if_missing: bool = True,
) -> Catalog | tuple[Catalog, Catalog]:
    """Loads DC1, downloading and caching it on first use.

    Both files are read either way -- the flag chooses how they are handed
    back, not how much is downloaded.

    Args:
        split: ``False`` (the default) returns one catalog holding both
            files, 434,476 rows, train first, with ``source`` marking which
            file each row came from. ``True`` returns ``(train, test)`` -- the
            challenge's own 43,486/390,990 split, for reproducing its numbers.
        data_home: Cache directory; see :func:`data_home`.
        download_if_missing: When ``False``, raise rather than reach for the
            network. Use it on a compute node with no outbound connection,
            having warmed the cache elsewhere.

    Returns:
        A :class:`Catalog`, or a tuple (train, test) of them. ``raw`` holds
        the six magnitudes and their six errors, in mag, as float32;
        ``redshift`` is the true redshift as float64.

    Raises:
        FileNotFoundError: If a file is not cached and
            ``download_if_missing`` is ``False``.
        OSError: If a download fails or does not match its checksum, if a
            cached file is incomplete and ``download_if_missing`` is
            ``False``, or if the cached test file no longer matches its
            checksum.
    """
    train = _load_split(
        "train", root=data_home, download_if_missing=download_if_missing
    )
    test = _load_split(
        "test", root=data_home, download_if_missing=download_if_missing
    )
    if split:
        return train, test
    return Catalog(
        split="train+test",
        raw=pd.concat([train.raw, test.raw], ignore_index=True),
        redshift=np.concatenate([train.redshift, test.redshift]),
        object_id=np.concatenate([train.object_id, test.object_id]),
        source=np.concatenate(
            [
                np.zeros(len(train), dtype=np.int8),
                np.ones(len(test), dtype=np.int8),
            ]
        ),
    )


def load_trainz(
    split: bool = False,
    *,
    data_home: str | pathlib.Path | None = None,
    download_if_missing: bool = True,
) -> tuple[_typing.FloatArray, ...]:
    """Loads the DC1 ``trainZ`` baseline PDFs.

    Every row is the same training-set N(z): the challenge's deliberately
    trivial estimator, and the floor any real method must clear. The two
    files store it differently: the test file as per-bin probabilities in
    the 200 bins of :data:`DC1_GRID`, the train file as a density sampled
    every 0.002 on ``0 <= z <= 2``. Both come back on :data:`DC1_GRID`, as
    densities at its bin centers that integrate to one as a histogram,
    ``sum(pdf * 0.01) == 1``: the test file's probabilities divided by the
    bin width, and the train file's density integrated over each bin (exact,
    as its edges fall on the train file's samples) and rescaled to unit mass.
    The two are different estimates of N(z), so their rows differ: the train
    file's is smooth, the test file's (the one the challenge scored) a
    histogram. Pass them through :meth:`lazy.grid.Grid.normalize` to score
    them under the grid's trapezoid convention, as the challenge did.

    Only one row of each file is read. With ``split`` true each array is a
    read-only view of that row repeated, so it costs no memory; copy it with
    ``np.array`` to write to it. The stacked array is a copy (0.7 GB).

    Args:
        split: Follows :func:`fetch_dc1`: ``False`` stacks the two files in
            the same order, so the rows line up with ``fetch_dc1()``; ``True``
            keeps them apart.
        data_home: Cache directory; see :func:`data_home`.
        download_if_missing: When ``False``, raise rather than reach for the
            network.

    Returns:
        A tuple (z_grid, pdfs), or (z_grid, train_pdfs, test_pdfs) when
        ``split`` is true. ``z_grid`` holds the 200 bin centers of
        :data:`DC1_GRID`, shape (200,); each PDF array has shape
        (n_galaxies, 200).

    Raises:
        FileNotFoundError: If a file is not cached and
            ``download_if_missing`` is ``False``.
        OSError: If a download fails or does not match its checksum, or a
            cached file is incomplete and ``download_if_missing`` is
            ``False``.
    """
    train, n_train = _load_trainz_split(
        "train", root=data_home, download_if_missing=download_if_missing
    )
    test, n_test = _load_trainz_split(
        "test", root=data_home, download_if_missing=download_if_missing
    )
    z_grid = DC1_GRID.centers
    if split:
        return (
            z_grid,
            np.broadcast_to(train, (n_train, train.size)),
            np.broadcast_to(test, (n_test, test.size)),
        )
    return z_grid, np.repeat(np.stack([train, test]), [n_train, n_test], axis=0)


def _load_split(
    name: str, *, root: str | pathlib.Path | None, download_if_missing: bool
) -> Catalog:
    """Loads one DC1 file as a :class:`Catalog`."""
    path = _cached_path(
        name, root=root, download_if_missing=download_if_missing
    )
    key = _CAT_KEYS[name]
    try:
        with np.load(path) as saved:
            cat = saved[key]
    except ValueError:
        # An object column (the test catalog's _merge) loads only with
        # pickle, which runs code, so the file must be the published one.
        # The bytes are checked and loaded through one handle, so a file
        # swapped in between is never the one unpickled.
        with open(path, "rb") as stream:
            _check_checksum(stream, _FILES[name])
            stream.seek(0)
            with np.load(stream, allow_pickle=True) as saved:
                cat = saved[key]
    raw = pd.DataFrame(
        {
            column: np.asarray(cat[column], dtype=np.float32)
            for column in RAW_COLUMNS
        }
    )
    redshift = np.asarray(cat["SPECZ"], dtype=np.float64)
    object_id = np.asarray(cat["ID"], dtype=np.int64)
    return Catalog(split=name, raw=raw, redshift=redshift, object_id=object_id)


def _load_trainz_split(
    name: str, *, root: str | pathlib.Path | None, download_if_missing: bool
) -> tuple[_typing.FloatArray, int]:
    """Loads one DC1 file's ``trainZ`` N(z) as a density on :data:`DC1_GRID`.

    Returns:
        The density at the bin centers, shape (200,), with
        ``sum(pdf * DC1_GRID.widths) == 1``, and the file's number of rows.
    """
    path = _cached_path(
        name, root=root, download_if_missing=download_if_missing
    )
    with np.load(path) as saved:
        z_grid = np.asarray(saved["z_grid"], dtype=float)
    row, n_rows = _first_row(path, _CDE_KEYS[name])
    edges = DC1_GRID.edges
    if z_grid.size == DC1_GRID.n_bins:  # Per-bin probabilities.
        if not np.allclose(z_grid, DC1_GRID.centers):
            raise OSError(f"{path} is not on the DC1 grid")
        mass = row
    else:  # A density sampled at z_grid, linear between the samples.
        cumulative = np.concatenate(
            [[0.0], np.cumsum(0.5 * (row[1:] + row[:-1]) * np.diff(z_grid))]
        )
        mass = np.diff(np.interp(edges, z_grid, cumulative))
    return mass / mass.sum() / np.diff(edges), n_rows


def _first_row(path: pathlib.Path, key: str) -> tuple[_typing.FloatArray, int]:
    """Reads the first row of a 2-D array in an ``.npz``, and its row count.

    Every ``trainZ`` row is the same, so this reads a few kB rather than the
    whole array (up to 0.6 GB).
    """
    with (
        zipfile.ZipFile(path) as archive,
        archive.open(f"{key}.npy") as member,
    ):
        version = np.lib.format.read_magic(member)
        if version == (1, 0):
            header = np.lib.format.read_array_header_1_0(member)
        else:
            header = np.lib.format.read_array_header_2_0(member)
        (n_rows, n_columns), fortran_order, dtype = header
        if fortran_order:  # The first row is not contiguous: read it all.
            with np.load(path) as saved:
                return np.asarray(saved[key][0], dtype=float), n_rows
        buffer = member.read(n_columns * dtype.itemsize)
    return np.frombuffer(buffer, dtype=dtype).astype(float), n_rows


def _cached_path(
    name: str, *, root: str | pathlib.Path | None, download_if_missing: bool
) -> pathlib.Path:
    """Returns the cached copy of the DC1 file ``name``, fetched if needed."""
    return _cached_file(
        _FILES[name],
        f"{_ZENODO}/{_FILES[name]}",
        root=root,
        download_if_missing=download_if_missing,
        hint="fetch_dc1()",
    )


def _cached_file(
    filename: str,
    url: str,
    *,
    root: str | pathlib.Path | None,
    download_if_missing: bool,
    hint: str,
) -> pathlib.Path:
    """Returns the cached copy of one remote file, fetched and checksummed.

    A cached copy whose size is not the published file's is fetched again,
    with a warning, or refused when ``download_if_missing`` is False.
    """
    dest = data_home(root) / filename
    size = _SIZES[filename]
    if _is_complete(dest, size):
        return dest
    if dest.exists():
        message = (
            f"{dest} is {dest.stat().st_size} bytes, not the {size} "
            "published, so the cached copy is incomplete or corrupted"
        )
        if not download_if_missing:
            raise OSError(f"{message}. Delete it and run {hint} again.")
        _warnings.warn(f"{message}; fetching it again", _warnings.LazyWarning)
    elif not download_if_missing:
        raise FileNotFoundError(
            f"{dest} is not cached and download_if_missing=False. "
            f"Run {hint} on a machine with network access first."
        )
    _download(url, dest, _SHA256[filename])
    return dest


def _checked_file(
    filename: str, url: str, root: str | pathlib.Path | None, name: str
) -> pathlib.Path:
    """The cached copy of one remote file of a dataset, checksummed once.

    Args:
        filename: The published file's name, a key of the checksum table.
        url: Where it is published.
        root: The ``data_home`` argument.
        name: The dataset's name, for the hint of an error.

    Raises:
        OSError: If the file cannot be fetched, or is not the published one.
    """
    path = _cached_file(
        filename,
        url,
        root=root,
        download_if_missing=True,
        hint=f"load_dataset({name!r})",
    )
    with open(path, "rb") as stream:
        _check_checksum(stream, filename)
    return path


_CHECKED: set[tuple[int, ...]] = set()
"""The files whose checksum this process has confirmed, by device, inode, size,
and modification and change times.
"""

_SETTLED_NS = 2_000_000_000
"""How long ago, in nanoseconds, a file must have last changed for its
confirmed checksum to be remembered. A file system stamps times from a clock
that ticks every few milliseconds, or every 2 s on FAT, so a rewrite within
one tick of the last change keeps every time. A rewrite after a file has been
unchanged for longer than one tick gets a later change time.
"""


def _check_checksum(stream: io.BufferedReader, filename: str) -> None:
    """Raises unless the open file holds the published bytes of ``filename``.

    Hashing reads the whole file, so each process hashes a file once, and
    again whenever it is replaced or rewritten: a rename gives it a new
    inode, and a write changes its change time, which no user can set. A
    file that changed less than :data:`_SETTLED_NS` ago is not remembered,
    since a rewrite within the same tick of the file system's clock would
    keep its times; it is hashed again at its next check.

    Args:
        stream: The file, open for reading in binary mode.
        filename: Its published name, a key of the checksum table.

    Raises:
        OSError: If the file's SHA-256 is not the published one.
    """
    key = _identity(os.fstat(stream.fileno()))
    if key in _CHECKED:
        return
    digest = hashlib.file_digest(stream, "sha256")
    if digest.hexdigest() != _SHA256[filename]:
        raise OSError(
            f"{stream.name} is not the published {filename}: its checksum "
            "differs. Delete it, and load it again to download it."
        )
    # A file written while it was hashed has new times: what was hashed
    # may not be what the key names.
    after = os.fstat(stream.fileno())
    settled = time.time_ns() - after.st_ctime_ns >= _SETTLED_NS
    if settled and _identity(after) == key:
        _CHECKED.add(key)


def _identity(stat: os.stat_result) -> tuple[int, ...]:
    """A file's device, inode, size, and modification and change times.

    Args:
        stat: The file's status, from ``os.fstat``.

    Returns:
        The five numbers; the times in nanoseconds.
    """
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


def _is_complete(path: pathlib.Path, size: int) -> bool:
    """Whether ``path`` exists and is ``size`` bytes long."""
    try:
        return path.stat().st_size == size
    except FileNotFoundError:
        return False


def _download(url: str, dest: pathlib.Path, sha256: str) -> None:
    """Fetches ``url`` to ``dest`` atomically, refusing a corrupted download.

    The download goes to a temporary file of its own next to ``dest``, so
    that processes fetching the same file into a shared cache never write
    to, or delete, one another's; the first to finish moves its copy into
    place and the others keep that one.

    Args:
        url: Where the file is published.
        dest: Where it is cached.
        sha256: Its SHA-256 checksum, as hex.

    Raises:
        OSError: If the download fails, stalls for longer than the timeout,
            or does not match its checksum.
    """
    _LOG.info("downloading %s", url)
    digest = hashlib.sha256()
    with (
        _home.atomic_file(dest) as out,
        urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT) as response,
    ):
        while chunk := response.read(_CHUNK_BYTES):
            out.write(chunk)
            digest.update(chunk)
        if digest.hexdigest() != sha256:
            raise OSError(
                f"checksum mismatch for {url}\n  got  {digest.hexdigest()}\n"
                f"  want {sha256}"
            )
    _LOG.info("cached %s (%.0f MB)", dest, dest.stat().st_size / 1e6)


# -- the spectroscopically selected split ----------------------------------


@dataclasses.dataclass(frozen=True)
class SelectionSplit:
    """A biased training set, and representative galaxies to calibrate with.

    What :func:`make_selection_split` returns:

    * :attr:`biased` -- the galaxies the selection function kept. Bright,
      incomplete, and truncated in redshift: the training set.
    * :attr:`calibration` -- a small sample distributed like the catalog.
      Not scored on: it is there to be *used*, as extra context, as importance
      weights, or as a recalibration set.
    * :attr:`test` -- the rest of the hold-out, distributed like the catalog
      and disjoint from everything above.
    * :attr:`unbiased` -- ``None`` unless ``control=True`` was asked for, in
      which case it holds exactly as many galaxies as :attr:`biased`, drawn at
      random from the same pool. It is the control that separates the
      selection from the sample size, for when that distinction is the
      question.

    :attr:`rows` holds each subset's positions in the parent catalog, so a
    split can be frozen to disk and reproduced later, and :attr:`meta` records
    how it was built.

    Attributes:
        biased: The non-representative training set.
        test: Representative galaxies, held out from everything else, to score
            on.
        calibration: A representative sample to repair the biased model with,
            or ``None``.
        unbiased: The size-matched random control, or ``None`` if it was not
            asked for.
        rows: Subset name -> sorted positions in the catalog the split was
            cut from.
        meta: How it was built: sizes, seeds, selection arguments, solver
            history.
        catalog: The catalog the split was cut from, for
            :meth:`summary`; ``None`` if it was not kept.
    """

    biased: Catalog
    test: Catalog
    calibration: Catalog | None
    unbiased: Catalog | None
    rows: dict[str, _typing.IntArray]
    meta: dict[str, Any]
    catalog: Catalog | None = dataclasses.field(
        default=None, repr=False, compare=False
    )

    def __repr__(self) -> str:
        sizes = ", ".join(
            f"{name}={len(cat):,}" for name, cat in self.catalogs.items()
        )
        return f"SelectionSplit({sizes})"

    @property
    def catalogs(self) -> dict[str, Catalog]:
        """The subsets by name, skipping any that were not asked for."""
        named = {"biased": self.biased}
        if self.unbiased is not None:
            named["unbiased"] = self.unbiased
        if self.calibration is not None:
            named["calibration"] = self.calibration
        named["test"] = self.test
        return named

    def summary(
        self, *, magnitude: str = "I", faint: float = 24.0
    ) -> pd.DataFrame:
        """Tabulates each subset: how many, how bright, how deep in redshift.

        The row labeled ``catalog`` is the catalog the split was cut from.
        Read it against ``test`` to see that the test set is representative,
        and against ``biased`` to see that the training set is not: on DC1 the
        selection moves the median magnitude about a magnitude brighter and
        cuts the faint fraction by roughly an order of magnitude.

        Args:
            magnitude: The band whose magnitudes are summarized.
            faint: The magnitude, in mag, beyond which a galaxy counts as
                faint.

        Returns:
            One row per subset, indexed by ``set``: the count, the median
            magnitude and redshift, the maximum redshift and the faint
            fraction.

        Raises:
            ValueError: If :attr:`catalog` was not kept and ``magnitude`` and
                ``faint`` are not the defaults, which :attr:`meta` records.
        """
        rows = [
            _describe(cat, magnitude=magnitude, faint=faint) | {"set": name}
            for name, cat in self.catalogs.items()
        ]
        if self.catalog is not None:
            whole = _describe(self.catalog, magnitude=magnitude, faint=faint)
        elif (magnitude, faint) == ("I", 24.0):
            whole = self.meta["catalog"]
        else:
            raise ValueError(
                "this split did not keep the catalogue it was cut from, so "
                "only magnitude='I' and faint=24 can be summarised for it"
            )
        rows.append(whole | {"set": "catalog"})
        return pd.DataFrame(rows).set_index("set")


def _describe(
    catalog: Catalog, *, magnitude: str = "I", faint: float = 24.0
) -> dict[str, Any]:
    """Returns the numbers that say whether two samples are drawn alike."""
    mag = catalog.raw[magnitude].to_numpy(dtype=float)
    return {
        "n": len(catalog),
        f"median_{magnitude}": float(np.median(mag)),
        "median_z": float(np.median(catalog.redshift)),
        "max_z": float(catalog.redshift.max()),
        f"frac_{magnitude}_gt_{faint:g}": float((mag > faint).mean()),
    }


def fetch_hsc_grid(
    *,
    data_home: str | pathlib.Path | None = None,
    download_if_missing: bool = True,
) -> selection.HSCGrid:
    """Loads the HSC spectroscopic success grid, downloading it on first use.

    About 14 MB, from the DESC ``rail_astro_tools`` repository at the commit
    :mod:`lazy.selection` was ported from. The loaded grid is memoised, so the
    per-pixel redshift ceilings are computed once per process however many
    splits you cut.

    Args:
        data_home: Cache directory; see :func:`data_home`.
        download_if_missing: When ``False``, raise rather than reach for the
            network.

    Returns:
        The grid.

    Raises:
        FileNotFoundError: If the grid is not cached and
            ``download_if_missing`` is ``False``.
        OSError: If the download fails or does not match its checksum, or
            the cached file is incomplete and ``download_if_missing`` is
            ``False``.
    """
    path = _cached_file(
        _HSC_FILE,
        f"{_RAIL}/{_HSC_FILE}",
        root=data_home,
        download_if_missing=download_if_missing,
        hint="fetch_hsc_grid()",
    )
    return _load_hsc_grid(path)


@functools.lru_cache(maxsize=4)
def _load_hsc_grid(path: pathlib.Path) -> selection.HSCGrid:
    """Reads a cached grid file once per process; the result is immutable."""
    return selection.HSCGrid.from_hdf5(path)


def make_selection_split(
    catalog: Catalog,
    *,
    n_train: int = N_TRAIN,
    n_calibration: int = N_CALIBRATION,
    control: bool = False,
    holdout_rows: npt.ArrayLike | None = None,
    grid: selection.HSCGrid | None = None,
    seed: int = 1,
    selection_seed: int = 12345,
    tolerance: int = 50,
    max_iterations: int = 8,
    initial_rate: float = 0.0864,
    **selection_options: Any,
) -> SelectionSplit:
    """Cuts a catalog into a biased training set, a control, and a test set.

    The recipe, in order:

    1. shuffle the catalog and cut it in two;
    2. the first part is the *pool*: apply
       :func:`~lazy.selection.grid_selection` to it, and what it keeps is
       :attr:`~SelectionSplit.biased`;
    3. the second part is the *hold-out*: split it at random into the
       calibration sample and the test set.

    Where the cut in step 1 falls is what sets the training-set size, because
    the selection keeps a near-fixed fraction of whatever it is shown. So the
    cut is solved for rather than chosen: the first pass places it using
    ``initial_rate``, measures what the selection actually kept, and re-places
    it, usually converging in two passes.

    The calibration sample comes *out* of the hold-out rather than on top of
    it, so no galaxy is both handed to a model and scored on.

    Note:
        The cut in step 1 is placed from the *measured* selection rate, so
        changing ``selection_seed`` or the selection arguments can move it by
        a few hundred galaxies and with it the hold-out, the calibration
        sample and the test set. When you are comparing selections, cut one
        split and carry :attr:`SelectionSplit.rows` between the runs rather
        than re-cutting.

        The training set cannot exceed what the selection returns on the
        whole catalog -- on DC1 that ceiling is 37,626 galaxies, and
        reaching it would leave nothing to test on.

    Args:
        catalog: The complete catalog to cut up, typically ``fetch_dc1()``
            -- both DC1 files merged, because the challenge's own division is
            far too small on the training side to survive a selection.
        n_train: How many galaxies the biased training set should end up
            with, to within ``tolerance``; positive. This, not the test
            fraction, is the knob worth turning: it is the axis a photo-z
            method is usually judged along.
        n_calibration: Size of the calibration sample, taken out of the
            hold-out; non-negative, and smaller than the hold-out. ``0``
            leaves the whole hold-out as the test set and
            :attr:`SelectionSplit.calibration` as ``None``.
        control: Also draw an unbiased training set of exactly the biased
            one's size from the same pool. Off by default: it answers a
            different question -- whether a result is the selection or merely
            the smaller sample -- and costs a second set of runs. It is drawn
            last, so turning it on leaves every other subset unchanged.
        holdout_rows: Restrict the hold-out to these rows: integer
            positions in the catalog, each at most once. The default
            shuffles the whole catalog, as above. Passing the rows of one
            source file keeps a model trained on the other file scorable on
            this test set without leakage.
        grid: The selection function; defaults to the cached HSC grid.
        seed: Seeds the hold-out draw, the control draw and the calibration
            steal.
        selection_seed: Seeds the selection's own per-pixel subsampling, and
            nothing else. Separate from ``seed`` so that the two questions --
            which galaxies a campaign got a redshift for, and which galaxies
            were held back from it -- can be re-rolled independently. RAIL's
            default is kept.
        tolerance: For the hold-out solver: how close to ``n_train`` is close
            enough. Capped at a tenth of ``n_train`` (but at least 1), so that
            a small training set is held to a matching precision.
        max_iterations: How many passes the hold-out solver may take.
        initial_rate: The selection rate the hold-out solver starts from
            (0.0864 is HSC's on a representative LSST-depth sample).
        **selection_options: Forwarded to
            :func:`~lazy.selection.grid_selection`: ``scaling_factor``,
            ``color_redshift_cut``, ``percentile_cut``, ``redshift_cut``,
            ``magnitude`` and ``color``.

    Returns:
        The split.

    Raises:
        ValueError: If a size is out of range, ``holdout_rows`` are not
            unique positions in the catalog, or they leave nothing to test
            on.
        RuntimeError: If the hold-out solver cannot reach ``n_train``, which
            means the catalog is too small for a training set that size,
            the selection keeps too little of it, or ``holdout_rows`` leave
            too much of the catalog to select from.
    """
    if grid is None:
        grid = fetch_hsc_grid()
    n = len(catalog)
    holdout_rows = (
        np.arange(n)
        if holdout_rows is None
        else _inputs.check_rows(holdout_rows, n, name="holdout_rows")
    )
    if n_calibration < 0 or n_train < 1:
        raise ValueError(
            "n_train must be positive and n_calibration non-negative"
        )
    if len(holdout_rows) <= n_calibration:
        raise ValueError(
            f"only {len(holdout_rows):,} rows may be held out, which leaves "
            f"nothing to test on after a calibration sample of "
            f"{n_calibration:,}"
        )

    rng = np.random.default_rng(seed)
    holdout, pool, biased_rows, history = _solve_holdout(
        catalog,
        rng.permutation(holdout_rows),
        n_train=n_train,
        n_calibration=n_calibration,
        grid=grid,
        selection_seed=selection_seed,
        tolerance=tolerance,
        max_iterations=max_iterations,
        initial_rate=initial_rate,
        selection_options=selection_options,
    )

    # The hold-out is already a random draw; its split into calibration and
    # test is another. The control comes last so that asking for it moves
    # nothing else.
    calibration_rows, test_rows = (
        holdout[:n_calibration],
        holdout[n_calibration:],
    )
    rows = {"biased": np.sort(biased_rows), "test": np.sort(test_rows)}
    if n_calibration:
        rows["calibration"] = np.sort(calibration_rows)
    n_overlap = None
    if control:
        unbiased_rows = rng.choice(pool, size=len(biased_rows), replace=False)
        rows["unbiased"] = np.sort(unbiased_rows)
        n_overlap = int(np.intersect1d(biased_rows, unbiased_rows).size)
    meta = {
        "n_catalog": n,
        "n_holdout": len(holdout),
        "n_pool": len(pool),
        "n_pool_unused": int(len(pool) - len(biased_rows)),
        "n_biased_also_unbiased": n_overlap,
        "seed": seed,
        "selection": {"seed": selection_seed} | dict(selection_options),
        "history": history,
        "catalog": _describe(catalog),
    }
    subsets = {name: catalog.take(rows[name], split=name) for name in rows}
    return SelectionSplit(
        biased=subsets["biased"],
        test=subsets["test"],
        calibration=subsets.get("calibration"),
        unbiased=subsets.get("unbiased"),
        rows=rows,
        meta=meta,
        catalog=catalog,
    )


def _solve_holdout(
    catalog: Catalog,
    candidates: _typing.IntArray,
    *,
    n_train: int,
    n_calibration: int,
    grid: selection.HSCGrid,
    selection_seed: int,
    tolerance: int,
    max_iterations: int,
    initial_rate: float,
    selection_options: Mapping[str, Any],
) -> tuple[
    _typing.IntArray, _typing.IntArray, _typing.IntArray, list[dict[str, Any]]
]:
    """Sizes the hold-out so that the selection keeps about ``n_train``.

    Args:
        catalog: The catalog being cut up.
        candidates: Shuffled rows the hold-out may be drawn from, in order.
        n_train: The target size of the biased training set.
        n_calibration: The calibration sample size; the hold-out keeps at
            least one row more.
        grid: The selection function.
        selection_seed: Seeds the selection's per-pixel subsampling.
        tolerance: How close to ``n_train`` is close enough.
        max_iterations: How many passes may be taken.
        initial_rate: The selection rate the first pass assumes.
        selection_options: Forwarded to
            :func:`~lazy.selection.grid_selection`.

    Returns:
        A tuple (holdout, pool, biased_rows, history) -- the hold-out rows, in
        draw order; the rest of the catalog, sorted; the pool rows the
        selection kept; and one record per pass.

    Raises:
        RuntimeError: If no pass lands within ``tolerance`` of ``n_train``,
            or the selection keeps nothing.
    """
    n = len(catalog)
    everything = np.arange(n)
    tolerance = min(tolerance, max(1, n_train // 10))
    rate = float(initial_rate)
    history: list[dict[str, Any]] = []
    for iteration in range(max_iterations):
        n_holdout = int(
            np.clip(
                round(n - n_train / rate), n_calibration + 1, len(candidates)
            )
        )
        holdout = candidates[:n_holdout]
        pool = np.setdiff1d(everything, holdout, assume_unique=True)
        keep, _ = selection.grid_selection(
            catalog.raw.iloc[pool],
            catalog.redshift[pool],
            grid=grid,
            seed=selection_seed,
            **selection_options,
        )
        biased_rows, n_selected = pool[keep], int(keep.sum())
        history.append(
            {
                "iteration": iteration,
                "n_holdout": n_holdout,
                "n_pool": len(pool),
                "n_biased": n_selected,
                "rate": float(n_selected / len(pool)),
            }
        )
        if n_selected == 0:
            raise RuntimeError(
                f"the selection kept none of the {len(pool):,} galaxies it was "
                "shown; check that the magnitude and colour columns are the "
                "ones the grid was built for, or ask for a larger training set"
            )
        if abs(n_selected - n_train) <= tolerance:
            return holdout, pool, biased_rows, history
        rate = n_selected / len(pool)
    raise _unsolved(history, n_train=n_train, n=n, n_candidates=len(candidates))


def _unsolved(
    history: list[dict[str, Any]], *, n_train: int, n: int, n_candidates: int
) -> RuntimeError:
    """Says why the hold-out solver could not reach ``n_train``.

    Args:
        history: The solver's record of its passes.
        n_train: The training-set size asked for.
        n: The catalog's size.
        n_candidates: How many rows may be held out.

    Returns:
        The error to raise.
    """
    best = min(
        (row["n_biased"] for row in history),
        key=lambda n_biased: abs(n_biased - n_train),
    )
    last = history[-1]
    message = (
        f"could not size a training set of {n_train:,} within "
        f"{len(history)} passes; the best was {best:,}. The selection keeps "
        f"about {last['rate']:.2%} of what it is shown, so "
    )
    if last["n_holdout"] == n_candidates and last["n_biased"] > n_train:
        n_min = n - n_candidates
        return RuntimeError(
            f"{message}the {n_min:,} galaxies that holdout_rows keeps from "
            f"being held out yield at least about "
            f"{int(last['rate'] * n_min):,}. Allow more rows to be held out, "
            "or ask for a larger training set."
        )
    return RuntimeError(
        f"{message}this catalogue cannot supply more than "
        f"~{int(last['rate'] * n):,} however it is cut, and a training set "
        "that size would leave nothing to test on."
    )


def fetch_dc1_biased(
    *,
    n_train: int = N_TRAIN,
    n_calibration: int = N_CALIBRATION,
    control: bool = False,
    seed: int = 1,
    selection_seed: int = 12345,
    data_home: str | pathlib.Path | None = None,
    download_if_missing: bool = True,
    **selection_options: Any,
) -> SelectionSplit:
    """Loads DC1 and cuts the spectroscopic-selection split from it.

    Both DC1 files are merged and reshuffled first. The challenge's own
    division cannot carry this experiment: the HSC selection keeps 3,186 of
    its 43,486 training galaxies, so a biased training set would also be a
    twelve-times smaller one.

    ``n_train`` cannot reach the 43,486 of the DC1 training file. The
    selection keeps 8.66 per cent of a representative sample, so all 434,476
    galaxies yield at most 37,626 -- and that with nothing left to test on.
    The default of 35,000 is the largest round number that still leaves a
    usable hold-out, and it is the size the runs reported for this work used.

    Args:
        n_train: See :func:`make_selection_split`.
        n_calibration: See :func:`make_selection_split`.
        control: See :func:`make_selection_split`.
        seed: See :func:`make_selection_split`.
        selection_seed: See :func:`make_selection_split`.
        data_home: See :func:`fetch_dc1`. Both DC1 files and the ~14 MB HSC
            grid must be available; on a node with no network, warm the cache
            elsewhere first.
        download_if_missing: See :func:`fetch_dc1`.
        **selection_options: See :func:`make_selection_split`.

    Returns:
        The split.

    Raises:
        FileNotFoundError: If a file is not cached and
            ``download_if_missing`` is ``False``.
        OSError: If a download fails or does not match its checksum, or a
            cached file is incomplete and ``download_if_missing`` is
            ``False``.
        RuntimeError: If the hold-out solver cannot reach ``n_train``.

    Examples:
        >>> split = fetch_dc1_biased()  # doctest: +SKIP
        >>> X = split.biased.features("mag-color")  # doctest: +SKIP
        >>> model.fit(X, split.biased.redshift)  # doctest: +SKIP
    """
    catalog = fetch_dc1(
        data_home=data_home, download_if_missing=download_if_missing
    )
    grid = fetch_hsc_grid(
        data_home=data_home, download_if_missing=download_if_missing
    )
    return make_selection_split(
        catalog,
        n_train=n_train,
        n_calibration=n_calibration,
        control=control,
        grid=grid,
        seed=seed,
        selection_seed=selection_seed,
        **selection_options,
    )


def _make_chirp(
    n_samples: int = 1000,
    *,
    noise: float = 0.2,
    n_gaps: int = 3,
    gap_width: float = 0.04,
    random_state: int | np.random.Generator | None = None,
) -> tuple[
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
]:
    """Generates the chirp dataset of :func:`load_dataset`.

    The curve, the gaps and the options are described there.

    Args:
        n_samples: Points evenly spaced over ``0 <= x <= 10``, before the gaps
            are cut.
        noise: The standard deviation of the noise on the training targets.
        n_gaps: How many chunks to cut out; 0 for none.
        gap_width: Each chunk's width, as a fraction of the range of ``x``.
        random_state: A seed or a NumPy Generator, for the noise and where the
            gaps fall.

    Returns:
        ``X_train, X_test, y_train, y_test``, in the order of
        :func:`sklearn.model_selection.train_test_split`. The features have
        shape (n_rows, 1), sorted by ``x``; ``y_test`` is the noise-free
        curve.

    Raises:
        ValueError: If the gaps do not fit in their segments, or a count is
            negative.
    """
    if n_samples < 1 or n_gaps < 0 or noise < 0:
        raise ValueError(
            "n_samples must be positive, n_gaps and noise non-negative: "
            f"{n_samples=}, {n_gaps=}, {noise=}"
        )
    if n_gaps and not 0 < gap_width * n_gaps < 1:
        raise ValueError(
            f"{n_gaps} gaps of width {gap_width} do not fit in the range"
        )
    rng = np.random.default_rng(random_state)
    x = np.linspace(0.0, 10.0, n_samples)
    y = (1.0 + 0.2 * x) * np.sin(2.0 * np.pi * (0.2 * x + 0.015 * x**2))
    width = 10.0 * gap_width
    segment = 10.0 / max(n_gaps, 1)
    starts = segment * np.arange(n_gaps) + rng.uniform(
        0.0, segment - width, n_gaps
    )
    in_gap = np.zeros(n_samples, dtype=bool)
    for start in starts:
        in_gap |= (x >= start) & (x <= start + width)
    y_train = y[~in_gap] + rng.normal(0.0, noise, int((~in_gap).sum()))
    return x[~in_gap, None], x[in_gap, None], y_train, y[in_gap]


@dataclasses.dataclass(frozen=True)
class Dataset:
    """A dataset, loaded by :func:`load_dataset`.

    Attributes:
        name: The name it was loaded by, a key of :func:`list_datasets`.
        X: The features as the source gives them, one row per sample;
            categorical columns keep the pandas ``category`` dtype, and those
            with a natural order (the cut, color and clarity of diamonds) are
            ordered from worst to best.
        y: The target, shape (n_rows,): float64 for regression, or an
            unordered :class:`pandas.Categorical` of labels for
            classification.
        target: The name of the target column at the source.
        description: What the dataset is, in one line.
        source: Where it comes from: ``"OpenML <data_id>"``,
            ``"OpenML task <task_id>"`` for a task of TabArena or
            OpenML-CTR23, a Zenodo record, or a MulTaBench repository on
            the Hugging Face Hub.
        license: The license the source states.
        url: The source's page for the dataset.
        citation: The reference to cite when using it, or ``""`` for none.
        modalities: The columns of text, images or time series, each
            mapped to ``"text"``, ``"image"`` or ``"time"``, as
            :class:`lazy.Tabularizer` takes them; empty for a dataset of
            numbers and categories only.
        task: ``"regression"`` or ``"classification"``.
    """

    name: str
    X: pd.DataFrame
    y: npt.NDArray[Any] | pd.Categorical
    target: str
    description: str
    source: str
    license: str
    url: str
    citation: str = ""
    modalities: Mapping[str, str] = dataclasses.field(default_factory=dict)
    task: Literal["regression", "classification"] = "regression"

    def __len__(self) -> int:
        return len(self.y)

    def __repr__(self) -> str:
        return (
            f"Dataset(name={self.name!r}, n_rows={len(self)}, "
            f"n_features={self.X.shape[1]}, target={self.target!r})"
        )


@dataclasses.dataclass(frozen=True)
class _Entry:
    """One row of the dataset registry, checked against its source.

    Attributes:
        data_id: The OpenML dataset id, or None for a dataset from
            elsewhere.
        target: The target column, OpenML's default target.
        n_rows: The number of rows.
        n_features: The number of feature columns, the target excluded.
        description: What the dataset is, in one line.
        license: The license the source states.
        citation: The reference to cite, or ``""``.
        ordered: The categorical columns with a natural order, each mapped to
            its categories from worst to best.
        generated: Whether the data is generated on the spot by
            :func:`_make_chirp` rather than downloaded.
        multabench: The MulTaBench dataset it is, or ``None``.
        openml_task: The OpenML task that fixes its splits, or ``None``.
        zenodo: The Zenodo record it is published in, or ``None``.
        options: The keywords of :func:`load_dataset` that it takes beyond
            the common ones.
        has_split: Whether it has a train/test split of its own.
        task: ``"classification"`` for a target of classes, whose labels
            :func:`load_dataset` keeps; ``"regression"`` for numbers, which
            it gives as float64.
        parser: The ARFF parser :func:`sklearn.datasets.fetch_openml` uses.
            ``"liac-arff"`` for a dataset with integer-valued nominal
            columns, whose categories pandas 3.1 reads as integers, which
            scikit-learn's pandas parser then fails on; ``"auto"`` (the
            pandas parser) otherwise.
    """

    data_id: int | None
    target: str
    n_rows: int
    n_features: int
    description: str
    license: str
    citation: str = ""
    ordered: Mapping[str, tuple[str, ...]] = dataclasses.field(
        default_factory=dict
    )

    generated: bool = False
    parser: Literal["auto", "liac-arff"] = "auto"
    multabench: _multabench.Table | None = None
    openml_task: _openml_tasks.Task | None = None
    zenodo: int | None = None
    options: frozenset[str] = frozenset()
    has_split: bool = False
    task: Literal["regression", "classification"] = "regression"

    @property
    def source(self) -> str:
        """Where the data comes from."""
        if self.generated:
            return "Generated"
        if self.multabench is not None:
            return f"Hugging Face multabench/{self.multabench.repo}"
        if self.zenodo is not None:
            return f"Zenodo {self.zenodo}"
        if self.openml_task is not None:
            return f"OpenML task {self.openml_task.task_id}"
        return f"OpenML {self.data_id}"

    @property
    def url(self) -> str:
        """The source's page for the data."""
        if self.generated:
            return (
                "https://lazy-tfm.readthedocs.io/en/latest/guide/datasets.html"
            )
        if self.multabench is not None:
            return (
                "https://huggingface.co/datasets/multabench/"
                + self.multabench.repo
            )
        if self.zenodo is not None:
            return f"https://zenodo.org/records/{self.zenodo}"
        if self.openml_task is not None:
            return f"https://www.openml.org/t/{self.openml_task.task_id}"
        return f"https://www.openml.org/d/{self.data_id}"


# Every OpenML entry is pinned to a data_id, not a name, so a new upload under
# the same name never changes what is loaded. Sizes, targets and licenses were
# read from each dataset's OpenML record and checked against the fetched data.
_REGISTRY: dict[str, _Entry] = {
    "california_housing": _Entry(
        data_id=44977,
        target="medianHouseValue",
        n_rows=20_640,
        n_features=8,
        description="Median house values of California census block groups",
        license="Public",
        citation="Pace & Barry 1997, Statistics & Probability Letters 33, 291",
    ),
    "insurance": _Entry(
        data_id=46931,
        target="charges",
        n_rows=1_338,
        n_features=6,
        description="Medical insurance charges of US individuals",
        license="DbCL v1.0",
    ),
    "diamonds": _Entry(
        data_id=46923,
        target="price",
        n_rows=53_940,
        n_features=9,
        description="Prices of round-cut diamonds, from ggplot2",
        license="MIT",
        citation="Wickham 2016, ggplot2: Elegant Graphics for Data Analysis",
        # OpenML stores the grades unordered. ggplot2 orders them too, but
        # its color runs from best (D) to worst (J); here all three rise.
        ordered={
            "cut": ("Fair", "Good", "Very Good", "Premium", "Ideal"),
            "color": ("J", "I", "H", "G", "F", "E", "D"),
            "clarity": ("I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"),
        },
    ),
    "kings_county": _Entry(
        data_id=44989,
        target="price",
        n_rows=21_613,
        n_features=21,
        description="House sale prices in King County, WA, 2014-2015",
        license="CC0",
        parser="liac-arff",
    ),
    "bike_sharing": _Entry(
        data_id=44063,
        target="count",
        n_rows=17_379,
        n_features=11,
        description="Hourly bike rental counts in Washington, DC",
        license="Public",
        citation=(
            "Fanaee-T & Gama 2013, Progress in Artificial Intelligence, 1-15"
        ),
        parser="liac-arff",
    ),
    "wine_quality": _Entry(
        data_id=46964,
        target="median_wine_quality",
        n_rows=6_497,
        n_features=12,
        description="Quality scores of red and white Portuguese wines",
        license="CC BY 4.0",
        citation="Cortez et al. 2009, Decision Support Systems 47, 547",
    ),
    "ames_housing": _Entry(
        data_id=43926,
        target="Sale_Price",
        n_rows=2_930,
        n_features=80,
        description="House sale prices in Ames, Iowa, 2006-2010",
        license="Public",
        citation="De Cock 2011, Journal of Statistics Education 19, 3",
    ),
    "concrete": _Entry(
        data_id=44959,
        target="strength",
        n_rows=1_030,
        n_features=8,
        description="Compressive strength of concrete from its mixture and age",
        license="CC BY 4.0",
        citation="Yeh 1998, Cement and Concrete Research 28, 1797",
    ),
    "energy": _Entry(
        data_id=44960,
        target="heating_load",
        n_rows=768,
        n_features=8,
        description="Heating load of simulated residential buildings",
        license="CC BY 4.0",
        citation="Tsanas & Xifara 2012, Energy and Buildings 49, 560",
    ),
    "kin8nm": _Entry(
        data_id=44980,
        target="y",
        n_rows=8_192,
        n_features=8,
        description="Simulated forward kinematics of an 8-link robot arm",
        license="Public",
    ),
    "protein": _Entry(
        data_id=44963,
        target="RMSD",
        n_rows=45_730,
        n_features=9,
        description="Deviation of protein tertiary structures, from CASP 5-9",
        license="CC BY 4.0",
    ),
    "yacht": _Entry(
        data_id=42370,
        target="Residuary.resistance",
        n_rows=308,
        n_features=6,
        description="Residuary resistance of sailing yacht hulls",
        license="CC0",
    ),
    "year": _Entry(
        data_id=44027,
        target="year",
        n_rows=515_345,
        n_features=90,
        description="Release years of songs from their audio timbre",
        # OpenML defers to the source; UCI states CC BY 4.0.
        license="CC BY 4.0",
        citation="Bertin-Mahieux et al. 2011, ISMIR, 591",
    ),
    "dc1": _Entry(
        data_id=None,
        target="redshift",
        n_rows=434_476,
        n_features=12,
        description="LSST DESC photo-z Data Challenge 1 galaxy photometry",
        license="CC BY 4.0",
        citation="Schmidt et al. 2020, MNRAS 499, 1587",
        zenodo=_DC1_RECORD,
        has_split=True,
    ),
    # The extragalactic objects of the first test file, which holds the
    # Deep Drilling Fields; the 227 galactic ones have no redshift.
    "plasticc_ddf": _Entry(
        data_id=None,
        target=_plasticc.TARGET,
        n_rows=32_699,
        n_features=11,
        description=(
            "PLAsTiCC simulated LSST light curves of extragalactic objects"
            " in the Deep Drilling Fields"
        ),
        license="CC BY 4.0",
        citation=(
            "The PLAsTiCC team et al. 2018, arXiv:1810.00001;"
            " Kessler et al. 2019, PASP 131, 094501"
        ),
        zenodo=_plasticc.RECORD,
        options=frozenset({"raw"}),
    ),
    # Every object of the same file, galactic ones too, with its class.
    "plasticc_ddf_classes": _Entry(
        data_id=None,
        target=_plasticc.CLASS_TARGET,
        n_rows=32_926,
        n_features=11,
        description=(
            "PLAsTiCC simulated LSST light curves in the Deep Drilling"
            " Fields, with their classes"
        ),
        license="CC BY 4.0",
        citation=(
            "The PLAsTiCC team et al. 2018, arXiv:1810.00001;"
            " Kessler et al. 2019, PASP 131, 094501"
        ),
        zenodo=_plasticc.RECORD,
        task="classification",
    ),
    # The defaults of _make_chirp: 1,000 points, gaps included.
    "chirp": _Entry(
        data_id=None,
        target="y",
        n_rows=1_000,
        n_features=1,
        description="A noisy chirp with chunks cut out, generated on the spot",
        license="MIT",
        generated=True,
        # The keywords load_dataset passes to _make_chirp.
        options=frozenset(
            {"n_samples", "noise", "n_gaps", "gap_width", "random_state"}
        ),
        has_split=True,
    ),
}

_MULTABENCH_CITATION = (
    "Arazi et al. 2026, MulTaBench: Benchmarking Multimodal Tabular"
    " Learning with Text and Image, NeurIPS, arXiv:2605.10616"
)


# MulTaBench's datasets, after the others; each keeps the licence of its
# source.
_REGISTRY.update(
    {
        f"multabench_{name}": _Entry(
            data_id=None,
            target=table.target,
            n_rows=table.n_rows,
            n_features=table.n_features,
            description=(
                f"MulTaBench {table.tier}, {table.modality}:"
                f" {name.replace('_', ' ')}"
            ),
            license=f"As its source states: {table.source}",
            citation=_MULTABENCH_CITATION,
            multabench=table,
            options=frozenset({"fold", "size", "images"}),
            has_split=True,
            task=table.task,
        )
        for name, table in _multabench.DATASETS.items()
    }
)


def _suite(suite: types.ModuleType) -> dict[str, _Entry]:
    """The entries of a suite's OpenML tasks, as ``"<PREFIX>_<name>"``.

    Args:
        suite: One of ``_SUITES``.

    Returns:
        The entries by name. Each task keeps the license that its suite
        states for its dataset.
    """
    return {
        f"{suite.PREFIX}_{name}": _Entry(
            data_id=task.data_id,
            target=task.target,
            n_rows=task.n_rows,
            n_features=task.n_features,
            description=f"{suite.NAME}: {task.description}",
            license=task.license,
            citation=suite.CITATION,
            parser=task.parser,
            ordered=task.ordered,
            openml_task=task,
            options=frozenset({"fold"}),
            has_split=True,
            task=task.task,
        )
        for name, task in suite.TASKS.items()
    }


# The suites of OpenML tasks, after MulTaBench.
for _entries in map(_suite, _SUITES):
    _REGISTRY.update(_entries)


def list_datasets() -> pd.DataFrame:
    """Lists the datasets :func:`load_dataset` knows, without downloading any.

    Returns:
        One row per dataset, indexed by name, with columns ``n_rows``,
        ``n_features``, ``target``, ``task``, ``description``, ``source``,
        ``license`` and ``url``.
    """
    rows = {
        name: {
            "n_rows": entry.n_rows,
            "n_features": entry.n_features,
            "target": entry.target,
            "task": entry.task,
            "description": entry.description,
            "source": entry.source,
            "license": entry.license,
            "url": entry.url,
        }
        for name, entry in _REGISTRY.items()
    }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "name"
    return table


_Target: TypeAlias = npt.NDArray[Any] | pd.Categorical
_XY: TypeAlias = tuple[pd.DataFrame, _Target]
_SplitXY: TypeAlias = tuple[pd.DataFrame, pd.DataFrame, _Target, _Target]


@typing.overload
def load_dataset(
    name: str,
    *,
    split: Literal[False] = ...,
    data_home: str | pathlib.Path | None = ...,
    return_X_y: Literal[False] = ...,
    **options: Any,
) -> Dataset: ...


@typing.overload
def load_dataset(
    name: str,
    *,
    split: Literal[False] = ...,
    data_home: str | pathlib.Path | None = ...,
    return_X_y: Literal[True],
    **options: Any,
) -> _XY: ...


@typing.overload
def load_dataset(
    name: str,
    *,
    split: Literal[True],
    data_home: str | pathlib.Path | None = ...,
    return_X_y: Literal[False] = ...,
    **options: Any,
) -> tuple[Dataset, Dataset]: ...


@typing.overload
def load_dataset(
    name: str,
    *,
    split: Literal[True],
    data_home: str | pathlib.Path | None = ...,
    return_X_y: Literal[True],
    **options: Any,
) -> _SplitXY: ...


@typing.overload
def load_dataset(
    name: str,
    *,
    split: bool = ...,
    data_home: str | pathlib.Path | None = ...,
    return_X_y: bool = ...,
    **options: Any,
) -> Dataset | _XY | tuple[Dataset, Dataset] | _SplitXY: ...


def load_dataset(
    name: str,
    *,
    split: bool = False,
    data_home: str | pathlib.Path | None = None,
    return_X_y: bool = False,
    **options: Any,
) -> Dataset | _XY | tuple[Dataset, Dataset] | _SplitXY:
    """Loads a demo dataset, downloading and caching it on first use.

    The datasets named ``"multabench_<name>"`` are MulTaBench's datasets:
    tables with columns of text or images, each pinned to a commit on the
    Hugging Face Hub and cached under ``data_home()/"multabench"``. They
    need the ``multabench`` extra, which reads their parquet tables. An
    image column holds the paths of the extracted image files, which
    :mod:`lazy.image` encoders read, and :attr:`Dataset.modalities` names
    the columns of text, images and time series; ``return_X_y`` leaves it
    out.

    The datasets named ``"tabarena_<name>"`` and ``"ctr23_<name>"`` are the
    tasks of TabArena and of OpenML-CTR23: OpenML datasets pinned to their
    ids and to the OpenML tasks that fix their splits. The user guide's page
    on datasets describes them.

    ``"plasticc_ddf"`` is PLAsTiCC's simulated LSST light curves of the
    extragalactic objects in the Deep Drilling Fields, from Zenodo record
    2539456, with the target ``true_z``. Each ``flux_<band>`` column, one
    per band of ``ugrizy``, holds per object a 1-D float64 array of that
    band's fluxes in order of time, which :mod:`lazy.time` encoders read;
    :attr:`Dataset.modalities` maps them to ``"time"``. With
    ``raw=True``, it is every DDF object, the 227 galactic ones included,
    with every column of the files: ``object_id``, every column of the
    metadata but ``true_z`` (the class ``true_target`` among them, and the
    other truth columns, which give the answer away), and per band
    ``mjd_<band>``, ``flux_<band>``, ``flux_err_<band>`` and
    ``detected_bool_<band>``, each cell a 1-D array of that band's points
    in order of time; ``true_z`` is ``NaN`` for a galactic object. The user
    guide's page on datasets describes every column. The two files (306
    MB) are parsed once, and each parsed table is cached beside them.
    ``"plasticc_ddf_classes"`` is every DDF object, galactic ones too, with
    the columns of ``"plasticc_ddf"`` and the target ``true_target``: the
    code of the model it was simulated from, one of 18, as an unordered
    :class:`pandas.Categorical` of strings (``"90"`` for a type Ia
    supernova), so that a model classifies it. It reads the table of
    ``raw=True``.

    The other datasets but DC1, PLAsTiCC and the chirp are OpenML datasets
    pinned to their ids, fetched with :func:`sklearn.datasets.fetch_openml`
    and cached under ``data_home()/"openml"``; later calls read the cache
    and need no network.
    DC1 is :func:`fetch_dc1`, both files, as the ``"mag-color"`` features.
    Categorical columns with a natural order, such as the grades of
    ``"diamonds"``, come as ordered categoricals, so ``.cat.codes`` turns
    them into integers that keep that order.

    ``"chirp"`` is generated on the spot, not downloaded: one feature ``x``
    and ``y = A(x) sin(phi(x))`` on ``0 <= x <= 10``, where the amplitude
    ``A(x) = 1 + 0.2 x`` grows from 1 to 3 and the frequency
    ``phi'(x) / 2 pi = 0.2 + 0.03 x`` from 0.2 to 0.5 cycles per unit of
    ``x``. Gaussian noise is added to the training rows, and ``n_gaps``
    chunks of ``x`` are cut out of them as the test rows, without noise, so
    the true curve is known where a model has to interpolate. The gaps never
    overlap: the range is cut into ``n_gaps`` equal segments and each segment
    holds one gap, placed at random.

    Args:
        name: A dataset's name, one of the index of :func:`list_datasets`.
        split: When ``True``, return the dataset's own train/test split:
            DC1's challenge split, the chirp's gaps as the test rows, or
            the split ``fold`` of MulTaBench, TabArena or OpenML-CTR23.
            The other OpenML datasets have none.
            When ``False``, the training and test rows come concatenated,
            in that order.
        data_home: Cache directory; see :func:`data_home`.
        return_X_y: When ``True``, return only the features and the target.
        **options: The chirp's options, which no other dataset takes:
            ``n_samples`` (points evenly spaced over ``0 <= x <= 10`` before
            the gaps are cut, default 1000), ``noise`` (the standard
            deviation of the noise on the training targets, default 0.2),
            ``n_gaps`` (how many chunks to cut out, 0 for none, default 3),
            ``gap_width`` (each chunk's width as a fraction of the range of
            ``x``, default 0.04) and ``random_state`` (a seed or a NumPy
            Generator, for the noise and where the gaps fall). A MulTaBench
            dataset's options, which no other dataset takes: ``fold`` (its
            split, 0 to 5, default 0) and ``size`` (``"10k"``, the default,
            for at most 10,000 training and 5,000 test rows, or
            ``"full"``), with ``split`` only; and ``images`` (whether to
            download the images, default ``True``; without them an image
            column holds the files' names within the dataset). A TabArena or
            OpenML-CTR23 dataset's option: ``fold`` (its split, default 0),
            with ``split`` only. PLAsTiCC's option: ``raw`` (whether to
            return every object and every column of the files, default
            ``False``).

    Returns:
        A :class:`Dataset`, or with ``return_X_y`` a tuple (X, y) of its
        features and its target, shape (n_rows,): float64 for regression,
        or an unordered :class:`pandas.Categorical` of labels for
        classification. With
        ``split``, a tuple (train, test) of Datasets, or with ``return_X_y``
        too, ``X_train, X_test, y_train, y_test``, in the order of
        :func:`sklearn.model_selection.train_test_split`. The chirp's rows
        are sorted by ``x`` within each part.

    Raises:
        ValueError: If ``name`` is not a known dataset, ``split`` is asked of
            one without a split, the source's categories of an ordered column
            are not the expected ones, the chirp's gaps do not fit in
            their segments or a count is negative, or ``fold`` or ``size``
            is given without ``split`` or is not one of its values.
        ImportError: If a MulTaBench dataset is asked for without pyarrow.
        TypeError: If ``options`` holds a keyword that the dataset does
            not take, or ``images`` or ``raw`` is not a bool.
        OSError: If a download fails or does not match its checksum.

    Examples:
        >>> X, y = load_dataset("yacht", return_X_y=True)  # doctest: +SKIP
        >>> train, test = load_dataset("chirp", split=True, random_state=0)
        >>> train.X.shape, test.X.shape
        ((881, 1), (119, 1))
    """
    entry = _REGISTRY.get(name)
    if entry is None:
        raise ValueError(
            f"unknown dataset {name!r}; choose one of {sorted(_REGISTRY)}"
        )
    unknown = set(options) - entry.options
    if unknown:
        raise TypeError(
            f"load_dataset({name!r}) got unexpected keywords {sorted(unknown)}"
        )
    if split and not entry.has_split:
        raise ValueError(
            f"{name!r} has no train/test split of its own; split it with"
            " sklearn.model_selection.train_test_split"
        )
    modalities: dict[str, str] = {}
    parts: list[tuple[pd.DataFrame, _Target]]
    if entry.multabench is not None:
        parts, modalities = _load_multabench(entry, split, data_home, **options)
    elif entry.openml_task is not None:
        parts = _load_openml_task(entry, name, split, data_home, **options)
    elif entry.generated:
        x_train, x_test, y_train, y_test = _make_chirp(**options)
        parts = [
            (pd.DataFrame({"x": x_train[:, 0]}), y_train),
            (pd.DataFrame({"x": x_test[:, 0]}), y_test),
        ]
    elif entry.zenodo == _plasticc.RECORD:
        X, labels, modalities = _plasticc.load(
            _resolve_home(data_home),
            lambda filename: _checked_file(
                filename, _plasticc.URL + filename, data_home, name
            ),
            classes=entry.target == _plasticc.CLASS_TARGET,
            **options,
        )
        parts = [(X, labels)]
    elif entry.data_id is None:
        catalogs = (
            fetch_dc1(data_home=data_home, split=True)
            if split
            else [fetch_dc1(data_home=data_home)]
        )
        parts = [
            (catalog.features("mag-color"), catalog.redshift)
            for catalog in catalogs
        ]
    else:
        parts = [_fetch_openml(entry, data_home)]
    if entry.task == "regression":
        parts = [(X, np.asarray(y, dtype=np.float64)) for X, y in parts]
    if not split and len(parts) > 1:
        joined_y: npt.NDArray[Any] | pd.Categorical = (
            pd.Categorical(
                pd.concat([pd.Series(y) for _, y in parts], ignore_index=True),
                ordered=False,
            ).remove_unused_categories()
            if entry.task == "classification"
            else np.concatenate([y for _, y in parts])
        )
        parts = [
            (
                pd.concat([X for X, _ in parts], ignore_index=True),
                joined_y,
            )
        ]
    if return_X_y:
        if split:
            (X_tr, y_tr), (X_te, y_te) = parts
            return X_tr, X_te, y_tr, y_te
        return parts[0]
    loaded = [
        Dataset(
            name=name,
            X=X,
            y=y,
            target=entry.target,
            description=entry.description,
            source=entry.source,
            license=entry.license,
            url=entry.url,
            citation=entry.citation,
            modalities=dict(modalities),
            task=entry.task,
        )
        for X, y in parts
    ]
    if split:
        return loaded[0], loaded[1]
    return loaded[0]


def _load_multabench(
    entry: _Entry,
    split: bool,
    root: str | pathlib.Path | None,
    *,
    fold: int | None = None,
    size: str | None = None,
    images: bool = True,
) -> tuple[list[tuple[pd.DataFrame, _Target]], dict[str, str]]:
    """A MulTaBench dataset, whole or as MulTaBench splits it.

    Args:
        entry: The dataset's entry.
        split: Whether to split it.
        root: The ``data_home`` argument.
        fold: The split, from 0 to 5; 0 when ``split`` and ``None``.
        size: ``"10k"`` or ``"full"``; ``"10k"`` when ``split`` and ``None``.
        images: Whether to download the images; see :func:`load_dataset`.

    Returns:
        The parts, (X, y) each, and the modalities of the columns.

    Raises:
        ValueError: If ``fold`` or ``size`` is given without ``split``, or
            is not one of its values.
    """
    if not split and (fold is not None or size is not None):
        raise ValueError(
            "fold and size choose a split of MulTaBench: pass split=True"
        )
    fold = 0 if fold is None else fold
    size = "10k" if size is None else size
    _multabench.check(fold, size)
    if not isinstance(images, bool):
        raise TypeError(f"images must be True or False: {images=}")
    table = entry.multabench
    assert table is not None
    X, y, modalities = _multabench.load(
        table, _resolve_home(root), images=images
    )
    if not split:
        return [(X, y)], modalities
    split_y = y if table.task == "classification" else None
    parts = [
        (X.iloc[rows], y[rows])
        for rows in _multabench.split(len(y), fold, size, y=split_y)
    ]
    return parts, modalities


def _fetch_openml(
    entry: _Entry, root: str | pathlib.Path | None
) -> tuple[pd.DataFrame, _Target]:
    """An OpenML dataset's features and target, from the cache once fetched.

    Args:
        entry: The dataset's entry.
        root: The ``data_home`` argument.

    Returns:
        The features, with ordered columns ordered as ``entry`` states, and
        the target as float64 for regression or an unordered
        :class:`pandas.Categorical` for classification, shape (n_rows,), in
        the dataset's order of rows.

    Raises:
        ValueError: If the source's categories of an ordered column are not
            the expected ones.
    """
    bunch = sklearn_datasets.fetch_openml(
        data_id=entry.data_id,
        # scikit-learn caches under <data_home>/openml itself.
        data_home=str(_resolve_home(root)),
        target_column=entry.target,
        as_frame=True,
        parser=entry.parser,
    )
    features = bunch.data
    for column, categories in entry.ordered.items():
        # Raises if the source's categories ever stop matching.
        # OpenML stores some as text, which becomes categories first.
        features[column] = (
            features[column]
            .astype("category")
            .cat.reorder_categories(categories, ordered=True)
        )
    if entry.task == "classification":
        return features, pd.Categorical(
            bunch.target, ordered=False
        ).remove_unused_categories()
    return features, np.asarray(bunch.target, dtype=np.float64)


def _load_openml_task(
    entry: _Entry,
    name: str,
    split: bool,
    root: str | pathlib.Path | None,
    *,
    fold: int | None = None,
) -> list[tuple[pd.DataFrame, _Target]]:
    """An OpenML task's dataset, whole or as its task splits it.

    Args:
        entry: The dataset's entry.
        name: Its name, for the hint of an error.
        split: Whether to split it.
        root: The ``data_home`` argument.
        fold: The split; 0 when ``split`` and ``None``.

    Returns:
        The parts, (X, y) each: the whole table, or its training and test
        rows.

    Raises:
        ValueError: If ``fold`` is given without ``split``, or is not one
            of the task's splits.
        OSError: If the split file cannot be fetched, or is not the
            published one.
    """
    if not split and fold is not None:
        raise ValueError("fold chooses a split of the task: pass split=True")
    task = entry.openml_task
    assert task is not None
    fold = 0 if fold is None else fold
    _openml_tasks.check(task, fold)
    X, y = _fetch_openml(entry, root)
    if not split:
        return [(X, y)]
    path = _checked_file(task.filename, task.url, root, name)
    return [
        (X.iloc[rows], y[rows])
        for rows in _openml_tasks.split(path, task, len(y), fold)
    ]


def _resolve_home(root: str | pathlib.Path | None) -> pathlib.Path:
    """:func:`data_home`, under a name the ``data_home`` argument hides."""
    return data_home(root)
