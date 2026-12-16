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
from engine.geometry.smoothing import simplify_shape, smooth_shape_chaikin
from engine.geometry.triangulation import PointMesh, image_to_point_mesh
from engine.image.contours import sketch_to_contours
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
