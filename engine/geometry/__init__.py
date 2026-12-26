"""2D geometry operations for PointArt Engine."""

from engine.geometry.bezier_fit import (
    CubicBezierSegment,
    bezier_segments_to_svg_d,
    fit_cubic_bezier,
)
from engine.geometry.boundaries import (
    BoundaryResult,
    extract_cluster_boundaries,
    extract_concave_hull_boundary,
    extract_mask_contours,
)
from engine.geometry.centerline import (
    CenterlineResult,
    CenterlineStroke,
    extract_detail_score_strokes,
    extract_sketch_centerlines,
    trace_skeleton_strokes,
)
from engine.geometry.extrusion_3d import (
    TriangleMesh,
    extrude_shape_to_mesh,
    merge_triangle_meshes,
)
from engine.geometry.fabrication_3d import (
    SUPPORTED_3D_PRESETS,
    Fabrication3DResult,
    build_fabrication_3d,
)
from engine.geometry.outlines import (
    OutlineDocument,
    OutlinePath,
    catmull_rom_to_bezier,
    image_to_outlines,
)
from engine.geometry.path_order import (
    PathOrderResult,
    optimize_score_stroke_order,
    order_cut_shapes_inside_out,
)
from engine.geometry.preflight import (
    PreflightIssue,
    PreflightReport,
    deduplicate_polylines,
    detect_duplicate_segments,
    run_preflight_check,
)
from engine.geometry.smoothing import simplify_shape, smooth_shape_chaikin
from engine.geometry.triangulation import (
    PointMesh,
    image_to_point_mesh,
    rasterize_smooth_point_mesh,
    sample_detail_points_from_image,
)

__all__ = [
    "BoundaryResult",
    "CenterlineResult",
    "CenterlineStroke",
    "CubicBezierSegment",
    "Fabrication3DResult",
    "OutlineDocument",
    "OutlinePath",
    "PathOrderResult",
    "PointMesh",
    "PreflightIssue",
    "PreflightReport",
    "SUPPORTED_3D_PRESETS",
    "TriangleMesh",
    "bezier_segments_to_svg_d",
    "build_fabrication_3d",
    "catmull_rom_to_bezier",
    "deduplicate_polylines",
    "detect_duplicate_segments",
    "extract_cluster_boundaries",
    "extract_concave_hull_boundary",
    "extract_detail_score_strokes",
    "extract_mask_contours",
    "extract_sketch_centerlines",
    "extrude_shape_to_mesh",
    "fit_cubic_bezier",
    "image_to_outlines",
    "image_to_point_mesh",
    "merge_triangle_meshes",
    "optimize_score_stroke_order",
    "order_cut_shapes_inside_out",
    "rasterize_smooth_point_mesh",
    "run_preflight_check",
    "sample_detail_points_from_image",
    "simplify_shape",
    "smooth_shape_chaikin",
    "trace_skeleton_strokes",
]
