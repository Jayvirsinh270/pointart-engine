"""End-to-end procedural geometry processing pipeline (GUI-independent)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from engine.data.point_set import PointSet
from engine.data.shape import Shape
from engine.generation.sampling import (
    generate_grid_points,
    generate_poisson_disk_points,
    generate_uniform_points,
)
from engine.geometry.boundaries import extract_cluster_boundaries
from engine.geometry.centerline import CenterlineStroke, extract_sketch_centerlines
from engine.geometry.outlines import OutlineDocument, image_to_outlines
from engine.geometry.smoothing import simplify_shape, smooth_shape_chaikin
from engine.geometry.triangulation import (
    PointMesh,
    image_to_point_mesh,
    rasterize_smooth_point_mesh,
)
from engine.image.contours import sketch_to_contours
from engine.image.cutout import extract_photo_cutout, render_laser_preview
from engine.image.plaque import generate_wood_plaque
from engine.procedural.builder import build_object_on_point_set
from engine.spatial.clustering import ClusterResult, cluster_points_dbscan
from engine.spatial.neighbors import NeighborGraph, find_k_nearest_neighbors


@dataclass(frozen=True)
class PipelineConfig:
    """Configurable parameters for running the PointArt Engine pipeline."""

    sampling_method: str = "grid"
    point_count: int = 3600
    bounds: tuple[float, float, float, float] = (0.0, 0.0, 16.0, 9.0)
    poisson_min_distance: float = 0.45
    seed: int | None = 42
    neighbor_k: int = 4
    dbscan_eps: float = 0.85
    dbscan_min_samples: int = 4
    hull_ratio: float = 0.3
    simplify_tolerance: float = 0.08
    smooth_iterations: int = 1
    sketch_method: str = "otsu"
    sketch_min_area: float = 25.0
    dark_foreground: bool = True
    include_engrave_details: bool = True
    include_score_lines: bool = True
    use_smart_cutout: bool = True
    cutout_model: str = "isnet-general-use"
    use_subject_priority: bool = True


@dataclass(frozen=True)
class PipelineResult:
    """Intermediate and final outputs of a full PointArt pipeline run."""

    point_set: PointSet
    neighbor_graph: NeighborGraph
    cluster_result: ClusterResult
    raw_shapes: list[Shape] = field(default_factory=list)
    cleaned_shapes: list[Shape] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    point_mesh: PointMesh | None = None
    outline_doc: OutlineDocument | None = None
    smooth_shading_image: np.ndarray | None = None
    cutout_layers: dict[str, list[Shape]] = field(default_factory=dict)
    cutout_preview_image: np.ndarray | None = None
    laser_preview_image: np.ndarray | None = None
    cutout_backend: str = ""
    score_strokes: list[CenterlineStroke] = field(default_factory=list)


def _clean_shapes(
    shapes: list[Shape],
    config: PipelineConfig,
    warnings: list[str],
) -> list[Shape]:
    """Apply simplification and Chaikin smoothing safely to each extracted Shape."""
    cleaned: list[Shape] = []
    for shape in shapes:
        current = shape
        try:
            if config.simplify_tolerance > 0.0:
                current = simplify_shape(current, tolerance=config.simplify_tolerance)
            if config.smooth_iterations > 0:
                current = smooth_shape_chaikin(current, iterations=config.smooth_iterations)
            cleaned.append(current)
        except ValueError as exc:
            warnings.append(f"Cleanup skipped for '{shape.shape_id}': {exc}")
            cleaned.append(shape)
    return cleaned


def process_point_set(
    point_set: PointSet,
    config: PipelineConfig | None = None,
) -> PipelineResult:
    """Run neighbors -> clustering -> boundary extraction -> cleanup on a PointSet."""
    cfg = config or PipelineConfig()
    warnings: list[str] = []

    neighbor_graph = find_k_nearest_neighbors(point_set, k=cfg.neighbor_k)
    cluster_result = cluster_points_dbscan(
        point_set,
        eps=cfg.dbscan_eps,
        min_samples=cfg.dbscan_min_samples,
    )
    boundary_results = extract_cluster_boundaries(
        cluster_result,
        ratio=cfg.hull_ratio,
    )

    raw_shapes: list[Shape] = []
    for b_res in boundary_results:
        raw_shapes.extend(b_res.shapes)
        warnings.extend(b_res.warnings)

    cleaned_shapes = _clean_shapes(raw_shapes, cfg, warnings)

    return PipelineResult(
        point_set=point_set,
        neighbor_graph=neighbor_graph,
        cluster_result=cluster_result,
        raw_shapes=raw_shapes,
        cleaned_shapes=cleaned_shapes,
        warnings=warnings,
    )


def _generate_base_points(cfg: PipelineConfig) -> PointSet:
    """Generate a base PointSet according to sampling_method in config."""
    if cfg.sampling_method == "grid":
        return generate_grid_points(count=cfg.point_count, bounds=cfg.bounds)
    if cfg.sampling_method == "uniform":
        return generate_uniform_points(
            count=cfg.point_count,
            bounds=cfg.bounds,
            seed=cfg.seed,
        )
    if cfg.sampling_method == "poisson":
        return generate_poisson_disk_points(
            min_distance=cfg.poisson_min_distance,
            bounds=cfg.bounds,
            max_points=cfg.point_count,
            seed=cfg.seed,
        )
    raise ValueError(
        f"Unsupported sampling_method {cfg.sampling_method!r}; "
        "expected 'grid', 'uniform', or 'poisson'."
    )


def run_point_pipeline(config: PipelineConfig | None = None) -> PipelineResult:
    """Generate points according to ``config`` and run the full geometry pipeline."""
    cfg = config or PipelineConfig()
    point_set = _generate_base_points(cfg)
    return process_point_set(point_set, cfg)


def run_prompt_pipeline(
    prompt: str,
    config: PipelineConfig | None = None,
) -> PipelineResult:
    """Generate base points and build a described object's parts on top of them."""
    cfg = config or PipelineConfig()
    point_set = _generate_base_points(cfg)
    cluster_result, neighbor_graph, shapes = build_object_on_point_set(
        prompt,
        point_set,
        neighbor_k=cfg.neighbor_k,
    )
    return PipelineResult(
        point_set=point_set,
        neighbor_graph=neighbor_graph,
        cluster_result=cluster_result,
        raw_shapes=shapes,
        cleaned_shapes=shapes,
        warnings=[],
    )


def run_sketch_pipeline(
    image_path: str | Path,
    config: PipelineConfig | None = None,
) -> PipelineResult:
    """Load a sketch image, extract contour points/shapes, and run neighbor/cluster stages."""
    cfg = config or PipelineConfig()
    sketch_res = sketch_to_contours(
        image_path,
        method=cfg.sketch_method,
        dark_foreground=cfg.dark_foreground,
        min_area=cfg.sketch_min_area,
        simplify_tolerance=cfg.simplify_tolerance if cfg.simplify_tolerance > 0.0 else None,
    )
    warnings = list(sketch_res.warnings)

    if sketch_res.point_sets:
        merged_coords = np.vstack([ps.points for ps in sketch_res.point_sets])
        point_set = PointSet(
            points=merged_coords,
            metadata={"source": "sketch", "path": str(image_path)},
        )
    else:
        point_set = PointSet(
            points=np.empty((0, 2), dtype=np.float64),
            metadata={"source": "sketch", "path": str(image_path)},
        )

    neighbor_graph = find_k_nearest_neighbors(point_set, k=cfg.neighbor_k)
    cluster_result = cluster_points_dbscan(
        point_set,
        eps=max(cfg.dbscan_eps, 5.0),
        min_samples=cfg.dbscan_min_samples,
    )
    cleaned_shapes = _clean_shapes(sketch_res.shapes, cfg, warnings)

    return PipelineResult(
        point_set=point_set,
        neighbor_graph=neighbor_graph,
        cluster_result=cluster_result,
        raw_shapes=list(sketch_res.shapes),
        cleaned_shapes=cleaned_shapes,
        warnings=warnings,
    )


def run_photo_cutout_pipeline(
    image_path: str | Path,
    config: PipelineConfig | None = None,
) -> PipelineResult:
    """Isolate a photo's main subject into CUT + ENGRAVE fabrication vector layers.

    Prefers the local ONNX Smart AI Cutout backend (``rembg`` / ``IS-Net`` / ``U2-Net``)
    when ``config.use_smart_cutout=True`` and installed, and falls back cleanly to the
    hardened zero-dependency CIELAB + GrabCut backend on any unavailability or error.
    """
    cfg = config or PipelineConfig()
    tol = cfg.simplify_tolerance if cfg.simplify_tolerance > 0.0 else 0.8
    fallback_warnings: list[str] = []
    mask_override = None
    backend_name = "cielab_plane_grabcut"

    if cfg.use_smart_cutout:
        from ai.cutout import (
            check_smart_cutout_availability,
            predict_smart_foreground_mask,
        )
        from engine.image.preprocessing import load_sketch_image

        avail = check_smart_cutout_availability()
        if avail.is_available:
            try:
                rgb_full = load_sketch_image(image_path)
                mask_override = predict_smart_foreground_mask(
                    rgb_full,
                    model_name=cfg.cutout_model,
                )
                backend_name = f"smart_onnx:{cfg.cutout_model}"
            except Exception as exc:  # noqa: BLE001 - safe fallback to GrabCut
                fallback_warnings.append(
                    f"Smart AI Cutout unavailable ({exc}); used GrabCut fallback."
                )
        else:
            fallback_warnings.append(
                "Smart AI Cutout (rembg/onnxruntime) not installed; used GrabCut fallback."
            )

    cutout = extract_photo_cutout(
        image_path,
        min_area=max(cfg.sketch_min_area, 80.0),
        simplify_tolerance=max(tol, 0.4),
        include_engrave_details=cfg.include_engrave_details,
        include_score_lines=cfg.include_score_lines,
        fill_interior=True,
        mask_override=mask_override,
        backend_name=backend_name,
    )
    laser_preview = render_laser_preview(cutout) if cutout.cut_shapes else None
    all_shapes = cutout.cut_shapes + cutout.engrave_shapes
    boundary_pts = [
        s.boundary_points.points for s in all_shapes if s.boundary_points is not None
    ]
    merged_pts = (
        np.vstack(boundary_pts) if boundary_pts else np.empty((0, 2), dtype=np.float64)
    )
    point_set = PointSet(
        points=merged_pts,
        metadata={"source": "photo_cutout", "path": str(image_path), "backend": backend_name},
    )
    return PipelineResult(
        point_set=point_set,
        neighbor_graph=NeighborGraph(
            point_set=point_set,
            edges=np.empty((0, 2), dtype=np.int64),
            distances=np.empty(0, dtype=np.float64),
            metadata={"method": backend_name},
        ),
        cluster_result=ClusterResult(
            point_set=point_set,
            labels=np.zeros(len(point_set), dtype=np.int64),
            metadata={"method": backend_name},
        ),
        raw_shapes=all_shapes,
        cleaned_shapes=all_shapes,
        warnings=fallback_warnings + list(cutout.warnings),
        cutout_layers=cutout.all_layers,
        cutout_preview_image=cutout.preview_rgba,
        laser_preview_image=laser_preview,
        cutout_backend=backend_name,
        score_strokes=list(cutout.score_strokes),
    )


def run_centerline_pipeline(
    image_path: str | Path,
    config: PipelineConfig | None = None,
) -> PipelineResult:
    """Trace a sketch or line-art drawing into single-line open SCORE centerlines."""
    cfg = config or PipelineConfig()
    res = extract_sketch_centerlines(
        image_path,
        use_adaptive_lighting=True,
        dark_foreground=cfg.dark_foreground,
    )
    all_pts = (
        np.vstack([st.points for st in res.strokes])
        if res.strokes
        else np.empty((0, 2), dtype=np.float64)
    )
    point_set = PointSet(
        points=all_pts,
        metadata={"source": "centerline_sketch", "path": str(image_path)},
    )
    return PipelineResult(
        point_set=point_set,
        neighbor_graph=NeighborGraph(
            point_set=point_set,
            edges=np.empty((0, 2), dtype=np.int64),
            distances=np.empty(0, dtype=np.float64),
            metadata={"method": "lee_skeleton_graph"},
        ),
        cluster_result=ClusterResult(
            point_set=point_set,
            labels=np.zeros(len(point_set), dtype=np.int64),
            metadata={"method": "lee_skeleton_graph"},
        ),
        raw_shapes=[],
        cleaned_shapes=[],
        warnings=list(res.warnings),
        score_strokes=list(res.strokes),
    )


def run_plaque_pipeline(
    image_path: str | Path,
    config: PipelineConfig | None = None,
    *,
    dot_columns: int = 120,
    hanging_hole: bool = False,
) -> PipelineResult:
    """Convert a dramatic/full-frame image into a halftone Wood Plaque laser design."""
    cfg = config or PipelineConfig()
    plaque = generate_wood_plaque(
        image_path,
        dot_columns=dot_columns,
        include_score_edges=cfg.include_score_lines,
        hanging_hole=hanging_hole,
    )
    all_shapes = plaque.cut_shapes + plaque.engrave_shapes
    cut_pts = [
        np.asarray(p.exterior.coords, dtype=np.float64)
        for s in plaque.cut_shapes
        for p in s.polygons()
    ]
    merged_pts = np.vstack(cut_pts) if cut_pts else np.empty((0, 2), dtype=np.float64)
    point_set = PointSet(
        points=merged_pts,
        metadata={"source": "wood_plaque", "path": str(image_path)},
    )
    return PipelineResult(
        point_set=point_set,
        neighbor_graph=NeighborGraph(
            point_set=point_set,
            edges=np.empty((0, 2), dtype=np.int64),
            distances=np.empty(0, dtype=np.float64),
            metadata={"method": "clahe_halftone_plaque"},
        ),
        cluster_result=ClusterResult(
            point_set=point_set,
            labels=np.zeros(len(point_set), dtype=np.int64),
            metadata={"method": "clahe_halftone_plaque"},
        ),
        raw_shapes=all_shapes,
        cleaned_shapes=all_shapes,
        warnings=list(plaque.warnings),
        cutout_layers=plaque.all_layers,
        laser_preview_image=plaque.preview_rgb,
        cutout_backend="clahe_halftone_plaque",
        score_strokes=list(plaque.score_strokes),
    )


def run_image_mesh_pipeline(
    image_path: str | Path,
    config: PipelineConfig | None = None,
) -> PipelineResult:
    """Reconstruct a full-color 2D image as a detail-aware Delaunay PointMesh."""
    cfg = config or PipelineConfig()
    importance_map = None
    if cfg.use_subject_priority:
        from ai.importance import SubjectPriorityDetector
        from engine.image.preprocessing import load_sketch_image

        raw_rgb = load_sketch_image(image_path)
        importance_map = SubjectPriorityDetector().predict(raw_rgb).priority_map

    mesh = image_to_point_mesh(
        image_path,
        point_count=max(cfg.point_count, 500),
        importance_map=importance_map,
        seed=cfg.seed,
    )
    pts = mesh.point_set.points
    tris = mesh.triangles
    # Build unique undirected mesh edges from Delaunay triangles
    raw_edges = np.vstack(
        (tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]])
    )
    ordered = np.sort(raw_edges, axis=1)
    unique_edges = np.unique(ordered, axis=0).astype(np.int64, copy=False)
    deltas = pts[unique_edges[:, 1]] - pts[unique_edges[:, 0]]
    edge_dists = np.hypot(deltas[:, 0], deltas[:, 1]).astype(np.float64)

    neighbor_graph = NeighborGraph(
        point_set=mesh.point_set,
        edges=unique_edges,
        distances=edge_dists,
        metadata={"method": "delaunay_mesh_edges"},
    )
    cluster_result = ClusterResult(
        point_set=mesh.point_set,
        labels=np.zeros(len(mesh.point_set), dtype=np.int64),
        metadata={"method": "point_mesh"},
    )
    return PipelineResult(
        point_set=mesh.point_set,
        neighbor_graph=neighbor_graph,
        cluster_result=cluster_result,
        raw_shapes=[],
        cleaned_shapes=[],
        warnings=[],
        point_mesh=mesh,
    )


def run_outline_pipeline(
    image_path: str | Path,
    config: PipelineConfig | None = None,
) -> PipelineResult:
    """Extract editable dot-connected vector outlines from a 2D image."""
    cfg = config or PipelineConfig()
    doc = image_to_outlines(
        image_path,
        seed=cfg.seed if cfg.seed is not None else 42,
    )

    if doc.paths:
        merged_pts = np.vstack([p.point_set.points for p in doc.paths])
        point_set = PointSet(
            points=merged_pts,
            metadata={"source": "vector_outlines", "path": str(image_path)},
        )
        edge_pairs: list[tuple[int, int]] = []
        offset = 0
        for outline in doc.paths:
            n = len(outline.point_set)
            for i in range(n - 1):
                edge_pairs.append((offset + i, offset + i + 1))
            if outline.closed and n >= 3:
                edge_pairs.append((offset + n - 1, offset))
            offset += n
        edges = (
            np.asarray(edge_pairs, dtype=np.int64)
            if edge_pairs
            else np.empty((0, 2), dtype=np.int64)
        )
        deltas = merged_pts[edges[:, 1]] - merged_pts[edges[:, 0]] if len(edges) else np.empty((0, 2))
        dists = np.hypot(deltas[:, 0], deltas[:, 1]).astype(np.float64) if len(edges) else np.empty(0, dtype=np.float64)
        labels = np.concatenate(
            [np.full(len(p.point_set), idx, dtype=np.int64) for idx, p in enumerate(doc.paths)]
        )
    else:
        point_set = PointSet(points=np.empty((0, 2), dtype=np.float64))
        edges = np.empty((0, 2), dtype=np.int64)
        dists = np.empty(0, dtype=np.float64)
        labels = np.empty(0, dtype=np.int64)

    return PipelineResult(
        point_set=point_set,
        neighbor_graph=NeighborGraph(
            point_set=point_set,
            edges=edges,
            distances=dists,
            metadata={"method": "outline_segments"},
        ),
        cluster_result=ClusterResult(
            point_set=point_set,
            labels=labels,
            metadata={"method": "outline_paths"},
        ),
        raw_shapes=[],
        cleaned_shapes=[],
        warnings=[],
        outline_doc=doc,
    )


def run_combined_pipeline(
    image_path: str | Path,
    config: PipelineConfig | None = None,
) -> PipelineResult:
    """Combine #1 Smooth Point-Color Shading + #2 Sharp Bezier Vector Outlines."""
    cfg = config or PipelineConfig()
    importance_map = None
    if cfg.use_subject_priority:
        from ai.importance import SubjectPriorityDetector
        from engine.image.preprocessing import load_sketch_image

        raw_rgb = load_sketch_image(image_path)
        importance_map = SubjectPriorityDetector().predict(raw_rgb).priority_map

    mesh = image_to_point_mesh(
        image_path,
        point_count=max(cfg.point_count, 500),
        importance_map=importance_map,
        seed=cfg.seed,
    )
    smooth_rgb = rasterize_smooth_point_mesh(mesh, max_render_dim=720)

    # Extract crisp Bezier detail outlines (without opaque fills so smooth shading shines through)
    raw_doc = image_to_outlines(
        image_path,
        num_regions=8,
        detail_tolerance=0.9,
        dot_spacing=10.0,
        min_region_area=40.0,
        include_detail_strokes=True,
        max_dimension=mesh.image_size[0] if mesh.image_size[0] >= mesh.image_size[1] else mesh.image_size[1],
        seed=cfg.seed if cfg.seed is not None else 42,
    )
    detail_only_paths = tuple(
        p for p in raw_doc.paths if p.layer == "details"
    )
    outline_doc = OutlineDocument(
        paths=detail_only_paths,
        image_size=mesh.image_size,
        metadata={**raw_doc.metadata, "mode": "combined_smooth_plus_outlines"},
    )

    if outline_doc.paths:
        outline_pts = np.vstack([p.point_set.points for p in outline_doc.paths])
        point_set = PointSet(
            points=outline_pts,
            metadata={"source": "combined_smooth_outlines", "path": str(image_path)},
        )
        labels = np.concatenate(
            [np.full(len(p.point_set), idx, dtype=np.int64) for idx, p in enumerate(outline_doc.paths)]
        )
    else:
        point_set = mesh.point_set
        labels = np.zeros(len(point_set), dtype=np.int64)

    return PipelineResult(
        point_set=point_set,
        neighbor_graph=NeighborGraph(
            point_set=point_set,
            edges=np.empty((0, 2), dtype=np.int64),
            distances=np.empty(0, dtype=np.float64),
            metadata={"method": "combined"},
        ),
        cluster_result=ClusterResult(
            point_set=point_set,
            labels=labels,
            metadata={"method": "combined"},
        ),
        raw_shapes=[],
        cleaned_shapes=[],
        warnings=[],
        point_mesh=mesh,
        outline_doc=outline_doc,
        smooth_shading_image=smooth_rgb,
    )
