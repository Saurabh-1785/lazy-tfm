# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""PLAsTiCC's Deep Drilling Field objects: light curves, redshifts, classes.

The Photometric LSST Astronomical Time-Series Classification Challenge
(PLAsTiCC; The PLAsTiCC team et al. 2018, arXiv:1810.00001) simulated three
years of LSST light curves. Its unblinded data, Zenodo record 2539456,
publish the true redshift of every object. The first file of test light
curves holds exactly the objects of the Deep Drilling Fields (DDF), the
fields LSST revisits most often. :func:`load` keeps the extragalactic ones,
with the host galaxy's photo-z and one series of fluxes per band, or with
``raw`` every object, every column of the metadata and every field of the
light curves, or with ``classes`` every object with the same features and
its class. :func:`lazy.datasets.load_dataset` downloads the files; this
module holds what is PLAsTiCC's own.
"""

from __future__ import annotations

from collections.abc import Callable
import pathlib
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from lazy import _home

__all__ = [
    "CLASS_TARGET",
    "RECORD",
    "SHA256",
    "SIZES",
    "TARGET",
    "URL",
    "load",
]

RECORD = 2539456
"""The Zenodo record of PLAsTiCC's unblinded data."""
URL = f"https://zenodo.org/records/{RECORD}/files/"
"""Where the record's files are published, each under its name."""

_LIGHT_CURVES = "plasticc_test_lightcurves_01.csv.gz"
_METADATA = "plasticc_test_metadata.csv.gz"
SIZES = {_LIGHT_CURVES: 148_537_739, _METADATA: 157_245_185}
"""The size in bytes of each file read."""
SHA256 = {
    _LIGHT_CURVES: (
        "388c76d92b3a9572f9beff646ec240e852c4be164c2a63d735247d0b810899f3"
    ),
    _METADATA: (
        "8048d59cf84ab30fa539ad69aeeebdac6c7347a149b8724e4a32adc9bbf6897e"
    ),
}
"""The SHA-256 checksum of each file read, as hex."""

TARGET = "true_z"
"""The target: the simulated redshift."""
CLASS_TARGET = "true_target"
"""The class target: the code of the model each object was simulated from."""
_FEATURES = ("hostgal_photoz", "hostgal_photoz_err", "mwebv", "ra", "decl")
_BANDS = "ugrizy"  # Passbands 0 to 5.
_FLUX = tuple(f"flux_{band}" for band in _BANDS)
# The columns of the light curves but object_id and passband, which place a
# point, with their types.
_POINTS: dict[str, type[np.generic]] = {
    "mjd": np.float64,
    "flux": np.float64,
    "flux_err": np.float64,
    "detected_bool": np.int64,
}
# The columns of the metadata but object_id, in the file's order, with their
# types.
_METADATA_COLUMNS: dict[str, type[np.generic]] = {
    "ra": np.float64,
    "decl": np.float64,
    "ddf_bool": np.int64,
    "hostgal_specz": np.float64,
    "hostgal_photoz": np.float64,
    "hostgal_photoz_err": np.float64,
    "distmod": np.float64,
    "mwebv": np.float64,
    "target": np.int64,
    "true_target": np.int64,
    "true_submodel": np.int64,
    TARGET: np.float64,
    "true_distmod": np.float64,
    "true_lensdmu": np.float64,
    "true_vpec": np.float64,
    "true_rv": np.float64,
    "true_av": np.float64,
    "true_peakmjd": np.float64,
    "libid_cadence": np.int64,
    **{f"tflux_{band}": np.float64 for band in _BANDS},
}
_TYPES: dict[str, type[np.generic]] = {
    "object_id": np.int64,
    "passband": np.int64,
    **_POINTS,
    **_METADATA_COLUMNS,
}
# Rows of the metadata, which covers all 3.5 million test objects, read at
# a time.
_CHUNK_ROWS = 500_000
# The parsed tables; a version changes with what _parse writes.
_CACHE = "plasticc_ddf-v1.npz"
_RAW_CACHE = "plasticc_ddf_raw-v1.npz"


def load(
    folder: pathlib.Path,
    fetch: Callable[[str], pathlib.Path],
    *,
    raw: bool = False,
    classes: bool = False,
) -> tuple[pd.DataFrame, npt.NDArray[Any] | pd.Categorical, dict[str, str]]:
    """Loads the DDF objects, parsing the files once.

    The parsed table is cached in ``folder``, one file for each value of
    ``raw``, and later loads read it alone; ``classes`` reads the raw one.

    Args:
        folder: The directory of the cache.
        fetch: Returns the local path of a published file, given its name,
            downloading it if needed.
        raw: Whether to load every object and every column of the files,
            rather than the extragalactic objects' features.
        classes: Whether to load every object with the features of the
            default table and its class as the target; not with ``raw``.

    Returns:
        A tuple (X, y, modalities), one row per object in order of
        ``object_id``. Without ``raw``, X holds the extragalactic objects'
        features: the host galaxy's photo-z and its error, the Milky Way's
        E(B-V), the position in degrees, and ``flux_<band>`` for each of
        ``ugrizy``, each cell a 1-D float64 array of that band's fluxes in
        order of time. With ``raw``, X holds every object: ``object_id``,
        every other column of the metadata but ``true_z``, as int64 or
        float64, then ``mjd_<band>``, ``flux_<band>``, ``flux_err_<band>``
        and ``detected_bool_<band>``, each cell a 1-D array of that band's
        points in order of time, float64 but the flags, which are bool.
        The target y is ``true_z``, shape (n_rows,), as float64, ``NaN``
        for a galactic object. The modalities map the flux columns to
        ``"time"``. With ``classes``, X is the default table's columns for
        every object, and y is ``true_target``, PLAsTiCC's code of each
        object's class, as an unordered pandas categorical of strings.

    Raises:
        TypeError: If ``raw`` is not a bool.
    """
    if not isinstance(raw, bool):
        raise TypeError(f"raw must be True or False: {raw=}")
    if classes:
        return _load_classes(folder, fetch)
    path = folder / (_RAW_CACHE if raw else _CACHE)
    if not path.exists():
        _write(path, _parse(fetch(_LIGHT_CURVES), fetch(_METADATA), raw))
    if raw:
        columns = ["object_id", *_METADATA_COLUMNS]
        columns.remove(TARGET)
    else:
        columns = list(_FEATURES)
    with np.load(path) as saved:
        X = pd.DataFrame({column: saved[column] for column in columns})
        y = saved[TARGET]
        bounds = np.cumsum(saved["counts"])[:-1]
        series = {
            field: np.split(saved[field], bounds)
            for field in (_POINTS if raw else ["flux"])
        }
    for field, parts in series.items():
        for band, letter in enumerate(_BANDS):
            X[f"{field}_{letter}"] = pd.Series(
                parts[band :: len(_BANDS)], dtype=object
            )
    return X, y, dict.fromkeys(_FLUX, "time")


def _load_classes(
    folder: pathlib.Path, fetch: Callable[[str], pathlib.Path]
) -> tuple[pd.DataFrame, pd.Categorical, dict[str, str]]:
    """Every object, with the default table's features, and its class.

    Reads the raw table, parsing it once, as :func:`load` with ``raw``.

    Returns:
        The tuple of :func:`load` with ``classes``.
    """
    path = folder / _RAW_CACHE
    if not path.exists():
        _write(path, _parse(fetch(_LIGHT_CURVES), fetch(_METADATA), True))
    with np.load(path) as saved:
        X = pd.DataFrame({column: saved[column] for column in _FEATURES})
        y = pd.Categorical(saved[CLASS_TARGET].astype(str), ordered=False)
        flux = np.split(saved["flux"], np.cumsum(saved["counts"])[:-1])
    for band, column in enumerate(_FLUX):
        X[column] = pd.Series(flux[band :: len(_BANDS)], dtype=object)
    return X, y, dict.fromkeys(_FLUX, "time")


def _parse(
    light_curves: pathlib.Path, metadata: pathlib.Path, raw: bool
) -> dict[str, Any]:
    """Parses the two CSV files into the arrays of the cache.

    Args:
        light_curves: The test light curves of the Deep Drilling Fields.
        metadata: The metadata of every test object.
        raw: Whether to keep every object, every column of the metadata
            and every field of the points, as :func:`load` says.

    Returns:
        Each column of the metadata that :func:`load` returns, and the
        target, shape (n_rows,), in order of ``object_id``; each field of
        the points, shape (n_points,), every object's points in order of
        object, band and time; and ``counts``, shape (n_rows, 6), the number
        of points of each object in each band. Without ``raw``, the fields
        are ``flux`` alone and the columns the features, all float64.
    """
    fields = list(_POINTS) if raw else ["flux"]
    columns = list(_METADATA_COLUMNS) if raw else [*_FEATURES, TARGET]
    points = pd.read_csv(
        light_curves,
        usecols=["object_id", "mjd", "passband", *fields],
        dtype=_TYPES,
    )
    ids = np.unique(points["object_id"])
    meta = pd.concat(
        chunk[chunk["object_id"].isin(ids)]
        for chunk in pd.read_csv(
            metadata,
            usecols=["object_id", *columns],
            dtype=_TYPES,
            skipinitialspace=True,  # The columns are padded with spaces.
            chunksize=_CHUNK_ROWS,
        )
    ).sort_values("object_id")
    if not raw:
        # Galactic objects have no redshift: true_z == 0.
        meta = meta[meta[TARGET] > 0]
    kept = meta["object_id"].to_numpy()
    if kept.size < ids.size:
        points = points[points["object_id"].isin(kept)]
    row = np.searchsorted(kept, points["object_id"].to_numpy())
    band = points["passband"].to_numpy()
    order = np.lexsort((points["mjd"].to_numpy(), band, row))
    counts = np.bincount(
        row * len(_BANDS) + band, minlength=kept.size * len(_BANDS)
    )
    arrays: dict[str, Any] = {
        column: meta[column].to_numpy() for column in columns
    }
    arrays |= {field: points[field].to_numpy()[order] for field in fields}
    arrays["counts"] = counts.reshape(kept.size, len(_BANDS))
    if raw:
        arrays["object_id"] = kept
        arrays["detected_bool"] = arrays["detected_bool"].astype(bool)
        redshift = arrays[TARGET]
        arrays[TARGET] = np.where(redshift > 0, redshift, np.nan)
    return arrays


def _write(path: pathlib.Path, arrays: dict[str, Any]) -> None:
    """Writes the cache whole, then moves it into place."""
    with _home.atomic_file(path) as out:
        np.savez(out, **arrays)
