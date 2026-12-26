"""Unit tests for 2D boundary and contour extraction."""

import cv2
import numpy as np
import pytest

from engine.data import PointSet
from engine.geometry import (
    BoundaryResult,
    extract_cluster_boundaries,
    extract_concave_hull_boundary,
    extract_mask_contours,
)
from engine.spatial import cluster_points_dbscan


def test_concave_hull_on_square_grid_points() -> None:
    """Concave hull of a dense square point grid produces a valid ~unit square."""
    xs, ys = np.meshgrid(np.linspace(0.0, 2.0, 6), np.linspace(0.0, 2.0, 6))
    ps = PointSet(points=np.column_stack((xs.ravel(), ys.ravel())))

    res = extract_concave_hull_boundary(ps, ratio=0.5)
    assert isinstance(res, BoundaryResult)
    assert len(res.shapes) == 1
    assert res.warnings == []
    assert res.shapes[0].is_valid
    assert res.shapes[0].area == pytest.approx(4.0, abs=0.2)


def test_concave_hull_reports_degenerate_and_too_few_points() -> None:
    """Too few points or collinear points produce clear warnings without crashing."""
    two_pts = PointSet(points=[[0.0, 0.0], [1.0, 1.0]])
    res_two = extract_concave_hull_boundary(two_pts)
    assert res_two.shapes == []
    assert any("At least 3 points" in w for w in res_two.warnings)

    collinear = PointSet(points=[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    res_col = extract_concave_hull_boundary(collinear)
    assert res_col.shapes == []
    assert any("Degenerate" in w for w in res_col.warnings)


def test_cluster_boundaries_extracts_separate_shapes() -> None:
    """extract_cluster_boundaries creates one Shape per non-noise cluster."""
    rng = np.random.default_rng(10)
    c1 = rng.uniform(0.0, 1.0, size=(30, 2))
    c2 = rng.uniform(5.0, 6.0, size=(30, 2))
    noise = np.array([[20.0, 20.0]])
    ps = PointSet(points=np.vstack((c1, c2, noise)))

    clusters = cluster_points_dbscan(ps, eps=0.6, min_samples=4)
    results = extract_cluster_boundaries(clusters, ratio=0.4)

    assert len(results) == 2
    assert all(len(r.shapes) == 1 and r.shapes[0].is_valid for r in results)


def test_extract_mask_contours_with_hole_and_disconnected_shapes() -> None:
    """OpenCV mask contour extraction handles outer+hole rings and reports disconnected shapes."""
    mask = np.zeros((120, 220), dtype=np.uint8)
    # Outer rectangle with an interior hole
    cv2.rectangle(mask, (10, 10), (90, 90), 255, thickness=-1)
    cv2.rectangle(mask, (30, 30), (70, 70), 0, thickness=-1)
    # Second disconnected rectangle
    cv2.rectangle(mask, (130, 20), (190, 80), 255, thickness=-1)

    res = extract_mask_contours(mask, min_area=10.0, flip_y=True)
    assert len(res.shapes) == 2
    assert res.is_disconnected
    assert any("Disconnected" in w for w in res.warnings)
    assert all(shape.is_valid for shape in res.shapes)
    # Verify at least one shape captured the interior hole
    hole_counts = [len(shape.polygons()[0].interiors) for shape in res.shapes]
    assert 1 in hole_counts


def test_extract_mask_contours_nested_hole_island_hole() -> None:
    """RETR_TREE preserves 4-level nesting: outer -> hole -> island -> inner hole."""
    mask = np.zeros((240, 240), dtype=np.uint8)
    # Depth 0: outer square
    cv2.rectangle(mask, (10, 10), (230, 230), 255, thickness=-1)
    # Depth 1: hole inside outer square
    cv2.rectangle(mask, (40, 40), (200, 200), 0, thickness=-1)
    # Depth 2: nested island inside hole
    cv2.rectangle(mask, (70, 70), (170, 170), 255, thickness=-1)
    # Depth 3: inner hole inside nested island
    cv2.rectangle(mask, (100, 100), (140, 140), 0, thickness=-1)

    res = extract_mask_contours(mask, min_area=10.0, flip_y=True, use_tree_hierarchy=True)
    assert res.metadata["retrieval_mode"] == "RETR_TREE"
    assert len(res.shapes) == 2
    assert all(s.is_valid for s in res.shapes)
    depths = sorted(s.metadata["hierarchy_depth"] for s in res.shapes)
    assert depths == [0, 2]
    assert all(len(s.polygons()[0].interiors) == 1 for s in res.shapes)


def test_extract_mask_contours_empty_and_validation() -> None:
    """Empty mask reports a warning; invalid mask shape or ratio raises ValueError."""
    empty_mask = np.zeros((32, 32), dtype=np.uint8)
    res = extract_mask_contours(empty_mask)
    assert res.shapes == []
    assert any("No contours" in w for w in res.warnings)

    with pytest.raises(ValueError, match="2D"):
        extract_mask_contours(np.zeros((4, 4, 3), dtype=np.uint8))

    ps = PointSet(points=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="ratio"):
        extract_concave_hull_boundary(ps, ratio=1.5)
