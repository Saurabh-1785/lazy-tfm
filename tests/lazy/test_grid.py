# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey

import copy
import pickle
import warnings

import numpy as np
import pytest

import lazy


def test_dc1_grid_matches_the_challenge_output_format():
    assert lazy.datasets.DC1_GRID.n_bins == 200
    assert lazy.datasets.DC1_GRID.y_min == 0.0
    assert lazy.datasets.DC1_GRID.y_max == 2.0
    assert np.allclose(lazy.datasets.DC1_GRID.widths, 0.01)


def test_from_centers_round_trips_a_uniform_grid():
    assert (
        lazy.Grid.from_centers(lazy.datasets.DC1_GRID.centers)
        == lazy.datasets.DC1_GRID
    )


def test_edges_must_increase():
    with pytest.raises(ValueError, match="strictly increasing"):
        lazy.Grid(np.array([0.0, 1.0, 0.5]), normalization="trapezoid")


def test_edges_are_immutable():
    grid = lazy.Grid.linear(0.0, 1.0, 4, normalization="trapezoid")
    with pytest.raises(ValueError):
        grid.edges[0] = -1.0


def test_normalize_gives_unit_trapezoid_mass():
    grid = lazy.Grid.linear(0.0, 2.0, 200, normalization="trapezoid")
    pdfs = np.random.default_rng(0).uniform(size=(5, 200))
    mass = np.trapezoid(grid.normalize(pdfs), grid.centers, axis=1)
    assert np.allclose(mass, 1.0)


def test_normalize_rescues_a_zero_row_instead_of_returning_nan():
    grid = lazy.Grid.linear(0.0, 2.0, 200, normalization="trapezoid")
    pdfs = np.zeros((2, 200))
    pdfs[1] = 1.0
    out = grid.normalize(pdfs)
    assert np.isfinite(out).all()
    assert np.allclose(np.trapezoid(out, grid.centers, axis=1), 1.0)


def test_cdf_starts_at_zero_and_ends_at_one():
    grid = lazy.Grid.linear(0.0, 2.0, 200, normalization="trapezoid")
    density = grid.normalize(np.ones((3, 200)))
    cdf = grid.cdf(density)
    assert np.allclose(cdf[:, 0], 0.0)
    assert cdf[:, -1] == pytest.approx(1.0, abs=1e-12)


def test_as_grid_accepts_centers_and_a_grid_but_not_none():
    grid = lazy.Grid.linear(0.0, 3.0, 30, normalization="trapezoid")
    assert lazy.as_grid(grid) is grid
    assert lazy.as_grid(np.linspace(0.05, 2.95, 30)) == grid
    with pytest.raises(ValueError, match="only the model knows"):
        lazy.as_grid(None)


def test_bin_index_clips_outside_the_grid():
    grid = lazy.Grid.linear(0.0, 1.0, 10, normalization="trapezoid")
    assert grid.bin_index([-5.0, 0.05, 0.95, 5.0]).tolist() == [0, 0, 9, 9]


def test_from_centers_refuses_centres_it_would_move():
    """Midpoint edges of [0, 1, 3] would put the middle centre at 1.25."""
    with pytest.raises(ValueError, match="Grid.from_edges"):
        lazy.Grid.from_centers([0.0, 1.0, 3.0])
    with pytest.raises(ValueError, match="from_edges"):
        lazy.as_grid(np.geomspace(0.01, 3.0, 50))


def test_from_centers_names_unsorted_centres():
    with pytest.raises(ValueError, match="centers must be strictly increasing"):
        lazy.Grid.from_centers([0.0, 2.0, 1.0])


def test_from_centers_accepts_float_rounded_uniform_centres():
    centers = np.linspace(0.005, 2.995, 300)
    assert np.allclose(lazy.Grid.from_centers(centers).centers, centers)


def test_cdf_column_zero_follows_the_normalisation_convention():
    """Zero by the trapezoid rule; half the first bin on a histogram grid."""
    density = np.random.default_rng(1).uniform(size=(3, 8))
    trapezoid = lazy.Grid.linear(0.0, 2.0, 8, normalization="trapezoid")
    np.testing.assert_array_equal(trapezoid.cdf(density)[:, 0], 0.0)
    histogram = lazy.Grid.linear(0.0, 2.0, 8, normalization="histogram")
    np.testing.assert_allclose(
        histogram.cdf(density)[:, 0], 0.5 * density[:, 0] * 0.25
    )
    assert "histogram grid" in lazy.Grid.cdf.__doc__


def test_equal_grids_hash_alike():
    grid = lazy.Grid.linear(0.0, 2.0, 20, normalization="trapezoid")
    nudged = lazy.Grid.from_edges(grid.edges + 1e-13, normalization="trapezoid")
    assert nudged == grid
    assert hash(nudged) == hash(grid)
    assert len({grid, nudged}) == 1


def test_a_grid_leaves_the_callers_edges_writeable():
    edges = np.linspace(0.0, 1.0, 11)
    grid = lazy.Grid.from_edges(edges, normalization="trapezoid")
    assert edges.flags.writeable
    assert not grid.edges.flags.writeable


def test_a_rebuilt_grid_equals_itself_far_from_zero():
    grid = lazy.Grid.linear(1e7, 1e7 + 10.0, 100, normalization="trapezoid")
    assert lazy.Grid.from_centers(grid.centers) == grid


def test_grids_whose_narrow_bins_differ_are_not_equal_far_from_zero():
    edges = np.array([0.0, 1e-7, 2e-7, 1.0])
    moved = np.array([0.0, 9e-7, 9.5e-7, 1.0])
    assert lazy.Grid.from_edges(
        1e6 + edges, normalization="trapezoid"
    ) != lazy.Grid.from_edges(1e6 + moved, normalization="trapezoid")


def test_grids_of_tiny_values_that_differ_are_not_equal():
    tiny = lazy.Grid.from_edges(
        [0.0, 1e-14, 2e-14, 3e-14], normalization="trapezoid"
    )
    assert tiny != lazy.Grid.from_edges(
        10 * tiny.edges, normalization="trapezoid"
    )


@pytest.mark.parametrize(
    "route",
    [copy.deepcopy, lambda grid: pickle.loads(pickle.dumps(grid))],
    ids=["deepcopy", "pickle"],
)
def test_a_copied_or_unpickled_grid_keeps_its_edges_read_only(route):
    grid = lazy.Grid.from_edges([0.0, 1.0, 3.0, 6.0], normalization="histogram")
    duplicate = route(grid)
    assert duplicate == grid
    assert not duplicate.edges.flags.writeable


_EDGES = np.linspace(0.0, 1.0, 5)
_BUILDERS = {
    "Grid": lambda **kwargs: lazy.Grid(_EDGES, **kwargs),
    "linear": lambda **kwargs: lazy.Grid.linear(0.0, 1.0, 4, **kwargs),
    "from_edges": lambda **kwargs: lazy.Grid.from_edges(_EDGES, **kwargs),
}


@pytest.mark.parametrize("build", _BUILDERS.values(), ids=_BUILDERS)
def test_a_grid_built_without_normalization_warns_once_and_stays_trapezoid(
    build,
):
    with pytest.warns(FutureWarning, match="lazy 0.8.0") as record:
        grid = build()
    assert len(record) == 1
    assert "normalization was not passed" in str(record[0].message)
    assert "'trapezoid' to 'histogram'" in str(record[0].message)
    assert "normalization='trapezoid' to keep" in str(record[0].message)
    assert record[0].filename == __file__
    assert grid.normalization == "trapezoid"


@pytest.mark.parametrize("normalization", ["trapezoid", "histogram"])
@pytest.mark.parametrize("build", _BUILDERS.values(), ids=_BUILDERS)
def test_a_grid_built_with_normalization_does_not_warn(build, normalization):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        grid = build(normalization=normalization)
    assert grid.normalization == normalization


def test_the_grids_lazy_builds_for_itself_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lazy.as_grid(np.linspace(0.05, 0.95, 10))
        lazy.base.default_grid(0.0, 1.0)
        copy.deepcopy(lazy.datasets.DC1_GRID)
