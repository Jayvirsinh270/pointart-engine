"""Shape data model for PointArt Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from shapely.geometry import MultiPolygon, Polygon
from shapely.validation import explain_validity

from engine.data.point_set import PointSet


@dataclass(frozen=True)
class Shape:
    """Immutable container for a validated 2D geometric shape.

    Geometry is kept separate from ``style`` and parent/child hierarchy metadata.

    Attributes:
        geometry: A non-empty, valid Shapely ``Polygon`` or ``MultiPolygon``.
        shape_id: Optional identifier for linking shapes and hierarchy.
        shape_type: Semantic or geometric type label (e.g. ``"polygon"``, ``"contour"``).
        boundary_points: Optional ``PointSet`` representing boundary vertices.
        parent_id: Optional identifier of a parent shape.
        child_ids: Tuple of child shape identifiers.
        style: Optional visual style attributes (kept separate from geometry).
        metadata: Optional dictionary of extraction or processing parameters.
    """

    geometry: Polygon | MultiPolygon
    shape_id: str = ""
    shape_type: str = "polygon"
    boundary_points: PointSet | None = None
    parent_id: str | None = None
    child_ids: tuple[str, ...] = ()
    style: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.geometry, (Polygon, MultiPolygon)):
            raise TypeError(
                f"geometry must be a Shapely Polygon or MultiPolygon, "
                f"got {type(self.geometry).__name__}."
            )
        if self.geometry.is_empty:
            raise ValueError("Shape geometry must not be empty.")
        if not self.geometry.is_valid:
            reason = explain_validity(self.geometry)
            raise ValueError(f"Shape geometry is invalid: {reason}")

        if self.boundary_points is not None and not isinstance(self.boundary_points, PointSet):
            raise TypeError(
                f"boundary_points must be a PointSet or None, "
                f"got {type(self.boundary_points).__name__}."
            )

        object.__setattr__(self, "child_ids", tuple(self.child_ids))
        object.__setattr__(self, "style", dict(self.style))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def area(self) -> float:
        """Return the geometric area of the shape."""
        return float(self.geometry.area)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return ``(min_x, min_y, max_x, max_y)`` bounding box."""
        min_x, min_y, max_x, max_y = self.geometry.bounds
        return (float(min_x), float(min_y), float(max_x), float(max_y))

    @property
    def is_valid(self) -> bool:
        """Return True if the underlying Shapely geometry is valid and non-empty."""
        return bool(not self.geometry.is_empty and self.geometry.is_valid)

    def polygons(self) -> list[Polygon]:
        """Return constituent ``Polygon`` objects (one for Polygon, N for MultiPolygon)."""
        if isinstance(self.geometry, Polygon):
            return [self.geometry]
        return list(self.geometry.geoms)

    def exterior_arrays(self) -> list[NDArray[np.float64]]:
        """Return exterior ring coordinate arrays ``(K, 2)`` for each polygon."""
        return [
            np.asarray(poly.exterior.coords, dtype=np.float64)
            for poly in self.polygons()
        ]
