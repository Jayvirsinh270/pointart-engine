"""2D geometry operations for PointArt Engine."""

from engine.geometry.boundaries import (
    BoundaryResult,
    extract_cluster_boundaries,
    extract_concave_hull_boundary,
    extract_mask_contours,
)
from engine.geometry.extrusion_3d import TriangleMesh, extrude_shape_to_mesh
from engine.geometry.smoothing import simplify_shape, smooth_shape_chaikin
from engine.geometry.triangulation import (
    PointMesh,
    image_to_point_mesh,
    sample_detail_points_from_image,
)

__all__ = [
    "BoundaryResult",
    "PointMesh",
    "TriangleMesh",
    "extract_cluster_boundaries",
    "extract_concave_hull_boundary",
    "extract_mask_contours",
    "extrude_shape_to_mesh",
    "image_to_point_mesh",
    "sample_detail_points_from_image",
    "simplify_shape",
    "smooth_shape_chaikin",
]
