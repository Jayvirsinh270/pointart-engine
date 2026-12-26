"""2D shape boundary extraction from point sets and binary masks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import shapely
from numpy.typing import ArrayLike, NDArray
from shapely.geometry import MultiPoint, MultiPolygon, Polygon
from shapely.validation import explain_validity

from engine.data.point_set import DEFAULT_COORDINATE_SYSTEM, PointSet
from engine.data.shape import Shape
from engine.spatial.clustering import NOISE_LABEL, ClusterResult


@dataclass(frozen=True)
class BoundaryResult:
    """Result of boundary extraction, including any validity or topology warnings.

    Attributes:
        shapes: List of valid ``Shape`` objects extracted from the input.
        warnings: Human-readable diagnostics for degenerate, invalid, or disconnected results.
        metadata: Dictionary of extraction method and parameters.
    """

    shapes: list[Shape] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_disconnected(self) -> bool:
        """Return True when extraction produced multiple disconnected polygon components."""
        return len(self.shapes) > 1


def _build_shape_from_polygon(
    polygon: Polygon,
    *,
    shape_id: str,
    shape_type: str,
    coordinate_system: str,
    metadata: dict[str, Any],
    warnings: list[str],
) -> Shape | None:
    """Validate a Shapely Polygon and wrap it in a Shape, recording warnings if invalid."""
    if polygon.is_empty or polygon.area <= 0.0:
        warnings.append(f"Skipped empty or zero-area polygon for '{shape_id}'.")
        return None
    if not polygon.is_valid:
        reason = explain_validity(polygon)
        warnings.append(f"Invalid polygon for '{shape_id}': {reason}.")
        return None

    coords = np.asarray(polygon.exterior.coords[:-1], dtype=np.float64)
    boundary_points = PointSet(
        points=coords,
        coordinate_system=coordinate_system,
        metadata={"source": shape_type, "shape_id": shape_id},
    )
    return Shape(
        geometry=polygon,
        shape_id=shape_id,
        shape_type=shape_type,
        boundary_points=boundary_points,
        metadata=metadata,
    )


def extract_concave_hull_boundary(
    point_set: PointSet,
    ratio: float = 0.3,
    allow_holes: bool = False,
    *,
    shape_id: str = "boundary_0",
) -> BoundaryResult:
    """Estimate a 2D boundary polygon for a PointSet using Shapely's concave hull.

    Args:
        point_set: Input ``PointSet``.
        ratio: Hull tightness in ``[0.0, 1.0]`` (0 = tightest, 1 = convex hull).
        allow_holes: Whether interior holes may be created.
        shape_id: Base identifier assigned to extracted ``Shape`` objects.

    Returns:
        A ``BoundaryResult`` with extracted ``Shape`` objects and diagnostic warnings.
    """
    if not isinstance(point_set, PointSet):
        raise TypeError(f"Expected a PointSet instance, got {type(point_set).__name__}.")
    if (
        isinstance(ratio, bool)
        or not isinstance(ratio, (int, float))
        or not math.isfinite(ratio)
        or not (0.0 <= ratio <= 1.0)
    ):
        raise ValueError(f"ratio must be a finite number in [0.0, 1.0], got {ratio!r}.")

    metadata = {
        "method": "concave_hull",
        "ratio": float(ratio),
        "allow_holes": bool(allow_holes),
    }
    warnings: list[str] = []

    if len(point_set) < 3:
        warnings.append(
            f"At least 3 points are required to form a 2D boundary, got {len(point_set)}."
        )
        return BoundaryResult(shapes=[], warnings=warnings, metadata=metadata)

    hull = shapely.concave_hull(
        MultiPoint(point_set.points),
        ratio=float(ratio),
        allow_holes=bool(allow_holes),
    )

    if hull.is_empty:
        warnings.append("Concave hull produced an empty geometry.")
        return BoundaryResult(shapes=[], warnings=warnings, metadata=metadata)

    if isinstance(hull, Polygon):
        shape = _build_shape_from_polygon(
            hull,
            shape_id=shape_id,
            shape_type="concave_hull",
            coordinate_system=point_set.coordinate_system,
            metadata=metadata,
            warnings=warnings,
        )
        shapes = [shape] if shape is not None else []
        return BoundaryResult(shapes=shapes, warnings=warnings, metadata=metadata)

    if isinstance(hull, MultiPolygon):
        shapes = []
        for idx, poly in enumerate(hull.geoms):
            shape = _build_shape_from_polygon(
                poly,
                shape_id=f"{shape_id}_part_{idx}",
                shape_type="concave_hull",
                coordinate_system=point_set.coordinate_system,
                metadata=metadata,
                warnings=warnings,
            )
            if shape is not None:
                shapes.append(shape)
        if len(shapes) > 1:
            warnings.append(
                f"Disconnected boundary: extracted {len(shapes)} separate polygon components."
            )
        return BoundaryResult(shapes=shapes, warnings=warnings, metadata=metadata)

    warnings.append(
        f"Degenerate boundary ({hull.geom_type}): points may be collinear or too sparse."
    )
    return BoundaryResult(shapes=[], warnings=warnings, metadata=metadata)


def extract_cluster_boundaries(
    cluster_result: ClusterResult,
    ratio: float = 0.3,
    allow_holes: bool = False,
) -> list[BoundaryResult]:
    """Extract a concave-hull boundary for each non-noise cluster in a ClusterResult."""
    if not isinstance(cluster_result, ClusterResult):
        raise TypeError(
            f"Expected a ClusterResult instance, got {type(cluster_result).__name__}."
        )

    results: list[BoundaryResult] = []
    cluster_ids = sorted(
        int(lbl) for lbl in np.unique(cluster_result.labels) if lbl != NOISE_LABEL
    )
    for cluster_id in cluster_ids:
        mask = cluster_result.labels == cluster_id
        cluster_points = PointSet(
            points=cluster_result.point_set.points[mask],
            point_ids=cluster_result.point_set.point_ids[mask]
            if cluster_result.point_set.point_ids is not None
            else None,
            coordinate_system=cluster_result.point_set.coordinate_system,
            metadata={"cluster_id": cluster_id},
        )
        results.append(
            extract_concave_hull_boundary(
                cluster_points,
                ratio=ratio,
                allow_holes=allow_holes,
                shape_id=f"cluster_{cluster_id}",
            )
        )
    return results


def _repair_and_extract_polygons(geom: shapely.Geometry) -> list[Polygon]:
    """Repair an invalid Shapely geometry and return its valid non-empty Polygon parts."""
    if geom.is_empty:
        return []
    candidate = geom if geom.is_valid else shapely.make_valid(geom)
    if isinstance(candidate, Polygon):
        return [candidate] if not candidate.is_empty and candidate.area > 0.0 else []
    polys: list[Polygon] = []
    if hasattr(candidate, "geoms"):
        for sub in candidate.geoms:
            polys.extend(_repair_and_extract_polygons(sub))
    return polys


def extract_mask_contours(
    mask: ArrayLike,
    *,
    min_area: float = 1.0,
    flip_y: bool = True,
    use_tree_hierarchy: bool = True,
) -> BoundaryResult:
    """Extract validated 2D polygon contours from a binary raster mask using OpenCV.

    Uses ``cv2.RETR_TREE`` by default to preserve arbitrary nesting depths (outer
    boundaries, holes, islands inside holes, and holes inside islands) via even-odd
    parent depth rules. Invalid polygons are repaired with ``shapely.make_valid``.

    Args:
        mask: 2D array where non-zero values represent foreground pixels.
        min_area: Minimum polygon area required to keep a contour (>= 0).
        flip_y: When True (default), convert image Y-down coordinates to
            ``cartesian_2d`` Y-up coordinates.
        use_tree_hierarchy: When True (default), use ``cv2.RETR_TREE`` for arbitrary
            nesting; when False, use legacy 2-level ``cv2.RETR_CCOMP``.

    Returns:
        A ``BoundaryResult`` containing validated ``Shape`` objects and warnings.
    """
    mask_arr = np.asarray(mask)
    if mask_arr.ndim != 2 or mask_arr.size == 0:
        raise ValueError(f"mask must be a non-empty 2D array, got shape {mask_arr.shape}.")
    if (
        isinstance(min_area, bool)
        or not isinstance(min_area, (int, float))
        or not math.isfinite(min_area)
        or min_area < 0
    ):
        raise ValueError(f"min_area must be a non-negative finite number, got {min_area!r}.")

    binary = (mask_arr > 0).astype(np.uint8) * 255
    retrieval_mode = cv2.RETR_TREE if use_tree_hierarchy else cv2.RETR_CCOMP
    contours, hierarchy = cv2.findContours(
        binary,
        retrieval_mode,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    coord_system = DEFAULT_COORDINATE_SYSTEM if flip_y else "image_2d"
    metadata = {
        "method": "mask_contours",
        "retrieval_mode": "RETR_TREE" if use_tree_hierarchy else "RETR_CCOMP",
        "min_area": float(min_area),
        "flip_y": bool(flip_y),
        "mask_shape": [int(mask_arr.shape[0]), int(mask_arr.shape[1])],
    }
    warnings: list[str] = []

    if not contours or hierarchy is None:
        warnings.append("No contours found in the binary mask.")
        return BoundaryResult(shapes=[], warnings=warnings, metadata=metadata)

    height = int(mask_arr.shape[0])
    hier = hierarchy[0]

    def _to_xy(contour: NDArray[np.int32]) -> NDArray[np.float64]:
        pts = contour.reshape(-1, 2).astype(np.float64)
        if flip_y:
            pts[:, 1] = (height - 1) - pts[:, 1]
        return pts

    children_map: dict[int, list[int]] = {i: [] for i in range(len(contours))}
    depths: list[int] = [0] * len(contours)
    for idx in range(len(contours)):
        parent_idx = int(hier[idx][3])
        if parent_idx != -1:
            children_map[parent_idx].append(idx)
        depth = 0
        cursor = parent_idx
        while cursor != -1:
            depth += 1
            cursor = int(hier[cursor][3])
        depths[idx] = depth

    shapes: list[Shape] = []
    # Even depths (0, 2, 4, ...) are solid exterior shells / nested islands.
    # Odd depths (1, 3, 5, ...) are interior holes belonging to their immediate parent shell.
    for idx, contour in enumerate(contours):
        if depths[idx] % 2 != 0:
            continue

        outer_pts = _to_xy(contour)
        if outer_pts.shape[0] < 3:
            warnings.append(f"Skipped degenerate outer contour {idx} with < 3 vertices.")
            continue

        holes: list[NDArray[np.float64]] = []
        for child_idx in children_map[idx]:
            hole_pts = _to_xy(contours[child_idx])
            if hole_pts.shape[0] >= 3:
                holes.append(hole_pts)

        raw_poly = Polygon(outer_pts, holes=holes if holes else None)
        if not raw_poly.is_valid:
            reason = explain_validity(raw_poly)
            repaired_polys = _repair_and_extract_polygons(raw_poly)
            if not repaired_polys:
                warnings.append(f"Invalid polygon for contour {idx} ({reason}); skipped.")
                continue
            warnings.append(f"Repaired invalid polygon for contour {idx} ({reason}).")
        else:
            repaired_polys = [raw_poly] if not raw_poly.is_empty and raw_poly.area > 0.0 else []

        for poly in repaired_polys:
            if poly.area < min_area:
                continue
            shape_meta = {
                **metadata,
                "hierarchy_depth": depths[idx],
                "hole_count": len(poly.interiors),
            }
            shape = _build_shape_from_polygon(
                poly,
                shape_id=f"contour_{len(shapes)}",
                shape_type="contour",
                coordinate_system=coord_system,
                metadata=shape_meta,
                warnings=warnings,
            )
            if shape is not None:
                shapes.append(shape)

    if len(shapes) > 1:
        warnings.append(
            f"Disconnected contours: extracted {len(shapes)} separate shapes from mask."
        )

    return BoundaryResult(shapes=shapes, warnings=warnings, metadata=metadata)
