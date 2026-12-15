"""Geometry cleanup: Ramer-Douglas-Peucker simplification and Chaikin smoothing."""

from __future__ import annotations

import math

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely.geometry import MultiPolygon, Polygon

from engine.data.point_set import DEFAULT_COORDINATE_SYSTEM, PointSet
from engine.data.shape import Shape


def _chaikin_closed_ring(
    coords: NDArray[np.float64],
    iterations: int,
) -> NDArray[np.float64]:
    """Apply closed-loop Chaikin corner-cutting to a ring of (K, 2) coordinates."""
    if coords.shape[0] < 4:
        return coords

    # Shapely rings repeat the first vertex at the end; strip duplicate before smoothing.
    ring = coords[:-1] if np.allclose(coords[0], coords[-1]) else coords
    if ring.shape[0] < 3:
        return coords

    current = ring.astype(np.float64, copy=True)
    for _ in range(iterations):
        nxt = np.roll(current, -1, axis=0)
        q_pts = 0.75 * current + 0.25 * nxt
        r_pts = 0.25 * current + 0.75 * nxt
        interleaved = np.empty((current.shape[0] * 2, 2), dtype=np.float64)
        interleaved[0::2] = q_pts
        interleaved[1::2] = r_pts
        current = interleaved

    return np.vstack((current, current[0:1]))


def _smooth_polygon(polygon: Polygon, iterations: int) -> Polygon:
    """Smooth a single Polygon's exterior and interior rings via Chaikin subdivision."""
    ext_coords = np.asarray(polygon.exterior.coords, dtype=np.float64)
    new_ext = _chaikin_closed_ring(ext_coords, iterations)

    new_holes = [
        _chaikin_closed_ring(np.asarray(hole.coords, dtype=np.float64), iterations)
        for hole in polygon.interiors
    ]

    candidate = Polygon(new_ext, holes=new_holes)
    if candidate.is_valid:
        return candidate

    repaired = shapely.make_valid(candidate)
    if isinstance(repaired, Polygon) and not repaired.is_empty:
        return repaired
    if isinstance(repaired, MultiPolygon) and not repaired.is_empty:
        largest = max(repaired.geoms, key=lambda g: g.area)
        if isinstance(largest, Polygon) and largest.is_valid:
            return largest
    raise ValueError("Chaikin smoothing produced an invalid non-polygonal geometry.")


def simplify_shape(
    shape: Shape,
    tolerance: float,
    *,
    preserve_topology: bool = True,
) -> Shape:
    """Simplify a Shape's boundary using Ramer-Douglas-Peucker without mutating the original.

    Args:
        shape: Input ``Shape``.
        tolerance: Maximum allowed geometric deviation (>= 0).
        preserve_topology: When True, prevent self-intersections and collapsed rings.

    Returns:
        A new simplified ``Shape``.
    """
    if not isinstance(shape, Shape):
        raise TypeError(f"Expected a Shape instance, got {type(shape).__name__}.")
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError(
            f"tolerance must be a non-negative finite number, got {tolerance!r}."
        )

    simplified_geom = shapely.simplify(
        shape.geometry,
        tolerance=float(tolerance),
        preserve_topology=bool(preserve_topology),
    )
    if not isinstance(simplified_geom, (Polygon, MultiPolygon)) or simplified_geom.is_empty:
        raise ValueError(
            f"Simplification with tolerance={tolerance} collapsed shape '{shape.shape_id}'."
        )

    coord_system = (
        shape.boundary_points.coordinate_system
        if shape.boundary_points is not None
        else DEFAULT_COORDINATE_SYSTEM
    )
    new_boundary_points = None
    if isinstance(simplified_geom, Polygon):
        ring_coords = np.asarray(simplified_geom.exterior.coords[:-1], dtype=np.float64)
        new_boundary_points = PointSet(
            points=ring_coords,
            coordinate_system=coord_system,
            metadata={"source": "simplified", "shape_id": shape.shape_id},
        )

    new_metadata = dict(shape.metadata)
    new_metadata["simplification"] = {
        "method": "ramer_douglas_peucker",
        "tolerance": float(tolerance),
        "preserve_topology": bool(preserve_topology),
    }

    return Shape(
        geometry=simplified_geom,
        shape_id=shape.shape_id,
        shape_type=shape.shape_type,
        boundary_points=new_boundary_points,
        parent_id=shape.parent_id,
        child_ids=shape.child_ids,
        style=shape.style,
        metadata=new_metadata,
    )


def smooth_shape_chaikin(
    shape: Shape,
    iterations: int = 2,
) -> Shape:
    """Smooth a Shape's polygon corners using Chaikin corner-cutting subdivision.

    Args:
        shape: Input ``Shape``.
        iterations: Number of subdivision passes (>= 0).

    Returns:
        A new smoothed ``Shape``.
    """
    if not isinstance(shape, Shape):
        raise TypeError(f"Expected a Shape instance, got {type(shape).__name__}.")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError(f"iterations must be a non-negative integer, got {iterations!r}.")

    if iterations == 0:
        return shape

    smoothed_polys = [_smooth_polygon(poly, iterations) for poly in shape.polygons()]
    new_geom: Polygon | MultiPolygon = (
        smoothed_polys[0] if len(smoothed_polys) == 1 else MultiPolygon(smoothed_polys)
    )

    coord_system = (
        shape.boundary_points.coordinate_system
        if shape.boundary_points is not None
        else DEFAULT_COORDINATE_SYSTEM
    )
    new_boundary_points = None
    if isinstance(new_geom, Polygon):
        ring_coords = np.asarray(new_geom.exterior.coords[:-1], dtype=np.float64)
        new_boundary_points = PointSet(
            points=ring_coords,
            coordinate_system=coord_system,
            metadata={"source": "chaikin_smoothed", "shape_id": shape.shape_id},
        )

    new_metadata = dict(shape.metadata)
    new_metadata["smoothing"] = {
        "method": "chaikin",
        "iterations": iterations,
    }

    return Shape(
        geometry=new_geom,
        shape_id=shape.shape_id,
        shape_type=shape.shape_type,
        boundary_points=new_boundary_points,
        parent_id=shape.parent_id,
        child_ids=shape.child_ids,
        style=shape.style,
        metadata=new_metadata,
    )
