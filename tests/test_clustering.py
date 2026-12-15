"""Unit tests for DBSCAN spatial clustering."""

import numpy as np
import pytest

from engine.data import PointSet
from engine.spatial import (
    NOISE_LABEL,
    ClusterResult,
    cluster_points_dbscan,
)


def test_dbscan_separated_clusters_and_noise_preserved() -> None:
    """DBSCAN identifies separated clusters and marks outliers as noise without deleting points."""
    cluster_a = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1]])
    cluster_b = np.array([[10.0, 10.0], [10.1, 10.0], [10.0, 10.1], [10.1, 10.1]])
    outliers = np.array([[50.0, 50.0], [-20.0, -20.0]])
    all_pts = np.vstack((cluster_a, cluster_b, outliers))
    ps = PointSet(points=all_pts)

    result = cluster_points_dbscan(ps, eps=0.3, min_samples=3)

    assert isinstance(result, ClusterResult)
    assert result.cluster_count == 2
    assert result.noise_count == 2
    assert len(result.point_set) == len(ps) == 10
    assert np.array_equal(result.point_set.points, all_pts)

    # First 4 points share a cluster; next 4 share another; last 2 are noise (-1).
    assert len(set(result.labels[:4])) == 1
    assert len(set(result.labels[4:8])) == 1
    assert result.labels[0] != result.labels[4]
    assert np.all(result.labels[8:] == NOISE_LABEL)


def test_dbscan_parameter_sensitivity_and_derived_point_set() -> None:
    """Changing eps affects cluster/noise counts; to_labeled_point_set is non-destructive."""
    pts = PointSet(
        points=[
            [0.0, 0.0],
            [0.2, 0.0],
            [0.4, 0.0],
            [1.0, 0.0],
            [1.2, 0.0],
            [1.4, 0.0],
        ]
    )

    tight = cluster_points_dbscan(pts, eps=0.25, min_samples=2)
    wide = cluster_points_dbscan(pts, eps=0.7, min_samples=2)

    assert tight.cluster_count == 2
    assert wide.cluster_count == 1

    derived = tight.to_labeled_point_set()
    assert "cluster_id" not in pts.attributes
    assert np.array_equal(derived.attributes["cluster_id"], tight.labels)
    assert derived.metadata["clustering"]["eps"] == 0.25


def test_dbscan_empty_and_single_point() -> None:
    """Empty and single-point PointSets are handled cleanly."""
    empty = PointSet(points=np.empty((0, 2), dtype=np.float64))
    empty_res = cluster_points_dbscan(empty, eps=0.5, min_samples=3)
    assert empty_res.cluster_count == 0
    assert empty_res.noise_count == 0

    single = PointSet(points=[[1.0, 2.0]])
    single_res = cluster_points_dbscan(single, eps=0.5, min_samples=2)
    assert single_res.cluster_count == 0
    assert single_res.noise_count == 1


def test_dbscan_validation() -> None:
    """Invalid PointSet, eps, or min_samples raise explicit errors."""
    ps = PointSet(points=[[0.0, 0.0], [1.0, 1.0]])

    with pytest.raises(TypeError, match="PointSet"):
        cluster_points_dbscan([[0.0, 0.0]])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="eps"):
        cluster_points_dbscan(ps, eps=0.0)

    with pytest.raises(ValueError, match="eps"):
        cluster_points_dbscan(ps, eps=np.inf)

    with pytest.raises(ValueError, match="min_samples"):
        cluster_points_dbscan(ps, eps=0.5, min_samples=0)
