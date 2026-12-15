"""Unit tests for spatial neighbor queries (cKDTree)."""

import numpy as np
import pytest

from engine.data import PointSet
from engine.spatial import (
    NeighborGraph,
    find_k_nearest_neighbors,
    find_radius_neighbors,
)


def test_knn_on_unit_square_corners() -> None:
    """For a unit square, k=2 connects the 4 perimeter edges (no diagonals, no duplicates)."""
    square = PointSet(points=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    graph = find_k_nearest_neighbors(square, k=2)

    assert isinstance(graph, NeighborGraph)
    assert graph.edge_count == 4
    expected_edges = {(0, 1), (0, 3), (1, 2), (2, 3)}
    actual_edges = {tuple(map(int, edge)) for edge in graph.edges}
    assert actual_edges == expected_edges
    assert np.allclose(graph.distances, np.ones(4, dtype=np.float64))


def test_radius_neighbors_on_unit_square() -> None:
    """Radius 1.05 finds the 4 unit edges; radius 1.5 also finds the 2 diagonals."""
    square = PointSet(points=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

    perimeter = find_radius_neighbors(square, radius=1.05)
    assert perimeter.edge_count == 4

    with_diagonals = find_radius_neighbors(square, radius=1.5)
    assert with_diagonals.edge_count == 6


def test_no_self_or_duplicate_edges_with_collinear_and_duplicate_points() -> None:
    """Even with duplicate coordinates, self-loops and duplicate pairs are excluded."""
    pts = PointSet(points=[[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    graph = find_k_nearest_neighbors(pts, k=10)

    assert np.all(graph.edges[:, 0] < graph.edges[:, 1])
    unique_pairs = {tuple(map(int, edge)) for edge in graph.edges}
    assert len(unique_pairs) == graph.edge_count == 6


def test_empty_and_single_point_return_no_edges() -> None:
    """Empty and single-point PointSets produce empty NeighborGraphs cleanly."""
    empty = PointSet(points=np.empty((0, 2), dtype=np.float64))
    single = PointSet(points=[[2.0, 3.0]])

    for ps in (empty, single):
        knn = find_k_nearest_neighbors(ps, k=3)
        rad = find_radius_neighbors(ps, radius=1.0)
        assert knn.edge_count == 0
        assert rad.edge_count == 0


def test_neighbor_query_validation() -> None:
    """Invalid PointSet, k, or radius raise explicit errors."""
    ps = PointSet(points=[[0.0, 0.0], [1.0, 0.0]])

    with pytest.raises(TypeError, match="PointSet"):
        find_k_nearest_neighbors([[0.0, 0.0]], k=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="k"):
        find_k_nearest_neighbors(ps, k=0)

    with pytest.raises(ValueError, match="radius"):
        find_radius_neighbors(ps, radius=0.0)

    with pytest.raises(ValueError, match="radius"):
        find_radius_neighbors(ps, radius=np.nan)
