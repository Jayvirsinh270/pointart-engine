"""Unit tests for Ramer-Douglas-Peucker simplification and Chaikin smoothing."""

import numpy as np
import pytest
from shapely.geometry import Polygon

from engine.data import Shape
from engine.geometry import simplify_shape, smooth_shape_chaikin


def test_simplify_shape_reduces_vertices_and_preserves_original() -> None:
    """RDP simplification reduces collinear/noisy vertices without mutating input Shape."""
    # Dense square with 10 points per edge + tiny jitter
    rng = np.random.default_rng(7)
    top = np.column_stack((np.linspace(0, 4, 10), np.full(10, 4.0) + rng.normal(0, 0.01, 10)))
    right = np.column_stack((np.full(10, 4.0) + rng.normal(0, 0.01, 10), np.linspace(4, 0, 10)))
    bottom = np.column_stack((np.linspace(4, 0, 10), np.zeros(10) + rng.normal(0, 0.01, 10)))
    left = np.column_stack((np.zeros(10) + rng.normal(0, 0.01, 10), np.linspace(0, 4, 10)))
    coords = np.vstack((top, right[1:], bottom[1:], left[1:-1]))

    original = Shape(geometry=Polygon(coords), shape_id="noisy_square")
    orig_vertex_count = len(original.exterior_arrays()[0]) - 1

    simplified = simplify_shape(original, tolerance=0.1)
    simp_vertex_count = len(simplified.exterior_arrays()[0]) - 1

    assert simplified.is_valid
    assert simp_vertex_count < orig_vertex_count
    assert simp_vertex_count == 4
    assert len(original.exterior_arrays()[0]) - 1 == orig_vertex_count
    assert simplified.metadata["simplification"]["method"] == "ramer_douglas_peucker"


def test_smooth_shape_chaikin_subdivides_and_validates() -> None:
    """Chaikin smoothing doubles ring vertices per iteration while preserving validity."""
    square = Shape(
        geometry=Polygon([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]),
        shape_id="square",
    )

    no_op = smooth_shape_chaikin(square, iterations=0)
    assert no_op is square

    smoothed = smooth_shape_chaikin(square, iterations=2)
    assert smoothed.is_valid
    # 4 vertices -> 8 -> 16 vertices (plus closing duplicate = 17)
    assert len(smoothed.exterior_arrays()[0]) - 1 == 16
    assert smoothed.area < square.area
    assert smoothed.metadata["smoothing"]["iterations"] == 2


def test_smoothing_and_simplification_validation() -> None:
    """Invalid Shape, tolerance, or iterations raise explicit errors."""
    square = Shape(geometry=Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]))

    with pytest.raises(TypeError, match="Shape"):
        simplify_shape("not_a_shape", tolerance=0.1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="tolerance"):
        simplify_shape(square, tolerance=-0.5)

    with pytest.raises(ValueError, match="iterations"):
        smooth_shape_chaikin(square, iterations=-1)
