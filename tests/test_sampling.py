"""Unit tests for 2D point sampling algorithms."""

import numpy as np
import pytest

from engine.generation import (
    generate_grid_points,
    generate_poisson_disk_points,
    generate_uniform_points,
)


def test_grid_sampling_1000_points_and_explicit_dimensions() -> None:
    """Grid sampling generates a structured rows x cols lattice of points."""
    ps = generate_grid_points(count=1000)
    assert len(ps) == 1000
    assert ps.metadata["method"] == "grid"
    assert ps.metadata["rows"] * ps.metadata["cols"] == 1000
    assert len(np.unique(ps.points[:, 0])) == ps.metadata["cols"]
    assert len(np.unique(ps.points[:, 1])) == ps.metadata["rows"]

    explicit = generate_grid_points(rows=3, cols=4, bounds=(0.0, 0.0, 3.0, 2.0))
    assert len(explicit) == 12
    assert explicit.bounds == (0.0, 0.0, 3.0, 2.0)

    single = generate_grid_points(rows=1, cols=1, bounds=(0.0, 0.0, 2.0, 4.0))
    assert np.allclose(single.points, [[1.0, 2.0]])

    empty = generate_grid_points(count=0)
    assert empty.is_empty


def test_grid_sampling_invalid_inputs() -> None:
    """Mismatched or negative grid dimensions raise ValueError."""
    with pytest.raises(ValueError, match="together"):
        generate_grid_points(rows=5)

    with pytest.raises(ValueError, match="non-negative"):
        generate_grid_points(rows=-1, cols=5)

    with pytest.raises(ValueError, match="count"):
        generate_grid_points(count=-10)


def test_uniform_sampling_count_bounds_and_seed() -> None:
    """Uniform sampling produces exact count within bounds and is seed-reproducible."""
    bounds = (-2.0, 5.0, 4.0, 10.0)
    ps_a = generate_uniform_points(count=1000, bounds=bounds, seed=123)
    ps_b = generate_uniform_points(count=1000, bounds=bounds, seed=123)
    ps_c = generate_uniform_points(count=1000, bounds=bounds, seed=456)

    assert len(ps_a) == 1000
    assert np.array_equal(ps_a.points, ps_b.points)
    assert not np.array_equal(ps_a.points, ps_c.points)
    assert ps_a.metadata["method"] == "uniform"
    assert ps_a.metadata["seed"] == 123

    xs = ps_a.points[:, 0]
    ys = ps_a.points[:, 1]
    assert np.all((xs >= bounds[0]) & (xs <= bounds[2]))
    assert np.all((ys >= bounds[1]) & (ys <= bounds[3]))


def test_uniform_sampling_zero_points() -> None:
    """Uniform sampling with count=0 returns an empty PointSet."""
    ps = generate_uniform_points(count=0, seed=1)
    assert ps.is_empty
    assert ps.points.shape == (0, 2)


def test_uniform_sampling_invalid_inputs() -> None:
    """Invalid count or bounds raise ValueError."""
    with pytest.raises(ValueError, match="count"):
        generate_uniform_points(count=-1)

    with pytest.raises(ValueError, match="count"):
        generate_uniform_points(count=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="bounds"):
        generate_uniform_points(count=10, bounds=(1.0, 0.0, 0.0, 1.0))


def test_poisson_disk_sampling_min_distance_and_determinism() -> None:
    """Poisson-disk sampling respects minimum separation, bounds, and seed."""
    min_dist = 0.08
    bounds = (0.0, 0.0, 1.0, 1.0)
    ps_a = generate_poisson_disk_points(min_distance=min_dist, bounds=bounds, seed=42)
    ps_b = generate_poisson_disk_points(min_distance=min_dist, bounds=bounds, seed=42)

    assert len(ps_a) > 10
    assert np.array_equal(ps_a.points, ps_b.points)
    assert ps_a.metadata["method"] == "poisson_disk"

    xs = ps_a.points[:, 0]
    ys = ps_a.points[:, 1]
    assert np.all((xs >= bounds[0]) & (xs <= bounds[2]))
    assert np.all((ys >= bounds[1]) & (ys <= bounds[3]))

    # Verify all pairwise distances are >= min_distance (within floating-point tolerance).
    diffs = ps_a.points[:, None, :] - ps_a.points[None, :, :]
    dist_matrix = np.hypot(diffs[:, :, 0], diffs[:, :, 1])
    np.fill_diagonal(dist_matrix, np.inf)
    assert np.min(dist_matrix) >= min_dist - 1e-12


def test_poisson_disk_sampling_max_points_and_invalid_inputs() -> None:
    """Poisson-disk sampling respects max_points and validates parameters."""
    capped = generate_poisson_disk_points(min_distance=0.05, max_points=25, seed=7)
    assert len(capped) == 25

    empty = generate_poisson_disk_points(min_distance=0.05, max_points=0, seed=7)
    assert empty.is_empty

    with pytest.raises(ValueError, match="min_distance"):
        generate_poisson_disk_points(min_distance=0.0)

    with pytest.raises(ValueError, match="max_points"):
        generate_poisson_disk_points(min_distance=0.1, max_points=-5)

    with pytest.raises(ValueError, match="k_candidates"):
        generate_poisson_disk_points(min_distance=0.1, k_candidates=0)
