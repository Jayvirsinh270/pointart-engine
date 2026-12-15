"""Unit tests for the Shape data model."""

import numpy as np
import pytest
from shapely.geometry import Polygon

from engine.data import PointSet, Shape


def test_shape_creation_and_properties() -> None:
    """Shape validates a Polygon and exposes area, bounds, and exterior arrays."""
    poly = Polygon([(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)])
    pts = PointSet(points=[[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]])
    shape = Shape(
        geometry=poly,
        shape_id="rect_1",
        shape_type="rectangle",
        boundary_points=pts,
        parent_id="scene_root",
        child_ids=("child_a",),
        style={"fill": "#ff0000"},
        metadata={"source": "test"},
    )

    assert shape.is_valid
    assert shape.area == pytest.approx(12.0)
    assert shape.bounds == (0.0, 0.0, 4.0, 3.0)
    assert len(shape.polygons()) == 1
    ext = shape.exterior_arrays()
    assert len(ext) == 1
    assert ext[0].shape == (5, 2)


def test_shape_rejects_empty_and_invalid_polygons() -> None:
    """Empty, self-intersecting (bowtie), or non-Polygon geometries raise errors."""
    with pytest.raises(TypeError, match="Polygon"):
        Shape(geometry="not_a_polygon")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="empty"):
        Shape(geometry=Polygon())

    bowtie = Polygon([(0.0, 0.0), (2.0, 2.0), (2.0, 0.0), (0.0, 2.0)])
    with pytest.raises(ValueError, match="invalid"):
        Shape(geometry=bowtie)
