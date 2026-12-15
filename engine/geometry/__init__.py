"""2D geometry operations for PointArt Engine."""

from engine.geometry.boundaries import (
    BoundaryResult,
    extract_cluster_boundaries,
    extract_concave_hull_boundary,
    extract_mask_contours,
)
from engine.geometry.smoothing import simplify_shape, smooth_shape_chaikin

__all__ = [
    "BoundaryResult",
    "extract_cluster_boundaries",
    "extract_concave_hull_boundary",
    "extract_mask_contours",
    "simplify_shape",
    "smooth_shape_chaikin",
]
