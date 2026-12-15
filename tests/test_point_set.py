"""Unit tests for the PointSet data model."""

from pathlib import Path

import numpy as np
import pytest

from engine.data import DEFAULT_COORDINATE_SYSTEM, PointSet


def test_point_set_creation_and_defaults() -> None:
    """PointSet normalizes coordinates to float64 and assigns sequential IDs."""
    ps = PointSet(points=[[0, 1], [2.5, -3.0], [4.0, 5.0]])

    assert len(ps) == 3
    assert not ps.is_empty
    assert ps.points.dtype == np.float64
    assert ps.points.shape == (3, 2)
    assert np.array_equal(ps.point_ids, np.array([0, 1, 2], dtype=np.int64))
    assert ps.coordinate_system == DEFAULT_COORDINATE_SYSTEM
    assert ps.bounds == (0.0, -3.0, 4.0, 5.0)


def test_point_set_empty_and_single_point() -> None:
    """Empty (0, 2) and single-point (1, 2) PointSets are handled cleanly."""
    empty = PointSet(points=np.empty((0, 2), dtype=np.float64))
    assert len(empty) == 0
    assert empty.is_empty
    assert empty.bounds is None

    single = PointSet(points=[[1.5, 2.5]])
    assert len(single) == 1
    assert single.bounds == (1.5, 2.5, 1.5, 2.5)


def test_point_set_preserves_immutability() -> None:
    """Mutating the caller's array does not alter PointSet; internal arrays are read-only."""
    source = np.array([[1.0, 2.0], [3.0, 4.0]])
    ps = PointSet(points=source)

    source[0, 0] = 999.0
    assert ps.points[0, 0] == 1.0

    with pytest.raises(ValueError):
        ps.points[0, 0] = 555.0


def test_point_set_rejects_invalid_shapes_and_non_finite_values() -> None:
    """Invalid array shapes, non-numeric values, and NaN/Inf raise ValueError."""
    with pytest.raises(ValueError, match="shape"):
        PointSet(points=[1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="shape"):
        PointSet(points=[[1.0, 2.0, 3.0]])

    with pytest.raises(ValueError, match="finite"):
        PointSet(points=[[1.0, np.nan]])

    with pytest.raises(ValueError, match="finite"):
        PointSet(points=[[np.inf, 2.0]])

    with pytest.raises(ValueError, match="numeric"):
        PointSet(points=[["a", "b"]])


def test_point_set_validates_ids_and_attributes() -> None:
    """point_ids and attributes must match point count and type constraints."""
    with pytest.raises(ValueError, match="length 2"):
        PointSet(points=[[0.0, 0.0], [1.0, 1.0]], point_ids=[0])

    with pytest.raises(ValueError, match="unique"):
        PointSet(points=[[0.0, 0.0], [1.0, 1.0]], point_ids=[5, 5])

    with pytest.raises(ValueError, match="integer dtype"):
        PointSet(points=[[0.0, 0.0], [1.0, 1.0]], point_ids=[0.5, 1.5])

    with pytest.raises(ValueError, match="Attribute 'label'"):
        PointSet(points=[[0.0, 0.0], [1.0, 1.0]], attributes={"label": [1]})


def test_point_set_json_round_trip(tmp_path: Path) -> None:
    """Saving to JSON and loading back preserves coordinates, IDs, attributes, and metadata."""
    original = PointSet(
        points=[[0.1, 0.2], [0.8, 0.9]],
        point_ids=[10, 20],
        coordinate_system="cartesian_2d",
        attributes={"region_id": [1, 2]},
        metadata={"seed": 42, "method": "uniform"},
    )
    out_file = tmp_path / "nested" / "points.json"

    saved_path = original.save_json(out_file)
    assert saved_path == out_file
    assert out_file.exists()

    loaded = PointSet.load_json(out_file)
    assert np.allclose(loaded.points, original.points)
    assert np.array_equal(loaded.point_ids, original.point_ids)
    assert loaded.coordinate_system == original.coordinate_system
    assert np.array_equal(loaded.attributes["region_id"], original.attributes["region_id"])
    assert loaded.metadata == original.metadata


def test_point_set_empty_json_round_trip(tmp_path: Path) -> None:
    """An empty PointSet survives JSON save/load without shape errors."""
    empty = PointSet(points=np.empty((0, 2), dtype=np.float64))
    out_file = tmp_path / "empty.json"
    empty.save_json(out_file)

    loaded = PointSet.load_json(out_file)
    assert loaded.is_empty
    assert loaded.points.shape == (0, 2)


def test_point_set_load_missing_file_raises(tmp_path: Path) -> None:
    """Loading a nonexistent JSON file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        PointSet.load_json(tmp_path / "missing.json")
