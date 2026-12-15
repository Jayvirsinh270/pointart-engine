"""Procedural 2D object-part templates mapped onto a PointSet grid."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon

from engine.data.point_set import PointSet
from engine.data.scene import Scene
from engine.data.shape import Shape
from engine.spatial.clustering import NOISE_LABEL, ClusterResult
from engine.spatial.neighbors import NeighborGraph


@dataclass(frozen=True)
class _PartSpec:
    """Internal specification for one semantic part of a procedural object."""

    name: str
    polygon: Polygon
    fill: str
    stroke: str
    fill_opacity: float = 0.35
    parent_name: str | None = None


def _regular_star(cx: float, cy: float, outer_r: float, inner_r: float, points: int = 5) -> Polygon:
    coords: list[tuple[float, float]] = []
    for idx in range(points * 2):
        angle = math.pi / 2.0 + idx * math.pi / points
        radius = outer_r if idx % 2 == 0 else inner_r
        coords.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
    return Polygon(coords)


def _ellipse(cx: float, cy: float, rx: float, ry: float, steps: int = 32) -> Polygon:
    angles = np.linspace(0.0, 2.0 * math.pi, steps, endpoint=False)
    coords = [(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in angles]
    return Polygon(coords)


def _build_house() -> list[_PartSpec]:
    return [
        _PartSpec(
            name="walls",
            polygon=Polygon([(4.5, 1.5), (11.5, 1.5), (11.5, 5.2), (4.5, 5.2)]),
            fill="#e6ccb2",
            stroke="#7f5539",
        ),
        _PartSpec(
            name="roof",
            polygon=Polygon([(3.8, 5.2), (8.0, 8.0), (12.2, 5.2)]),
            fill="#c1121f",
            stroke="#780000",
        ),
        _PartSpec(
            name="door",
            polygon=Polygon([(7.2, 1.5), (8.8, 1.5), (8.8, 3.8), (7.2, 3.8)]),
            fill="#9c6644",
            stroke="#582f0e",
        ),
        _PartSpec(
            name="window_left",
            polygon=Polygon([(5.3, 3.1), (6.5, 3.1), (6.5, 4.3), (5.3, 4.3)]),
            fill="#90e0ef",
            stroke="#0077b6",
        ),
        _PartSpec(
            name="window_right",
            polygon=Polygon([(9.5, 3.1), (10.7, 3.1), (10.7, 4.3), (9.5, 4.3)]),
            fill="#90e0ef",
            stroke="#0077b6",
        ),
    ]


def _build_bird() -> list[_PartSpec]:
    return [
        _PartSpec(
            name="body",
            polygon=_ellipse(7.5, 4.2, 2.4, 1.35),
            fill="#4ea8de",
            stroke="#1d3557",
        ),
        _PartSpec(
            name="wing",
            polygon=Polygon([(6.2, 4.4), (8.2, 4.6), (7.4, 6.4), (5.8, 5.5)]),
            fill="#48bfe3",
            stroke="#1d3557",
            parent_name="body",
        ),
        _PartSpec(
            name="tail",
            polygon=Polygon([(5.2, 4.3), (3.4, 5.3), (3.8, 4.0), (3.3, 3.2)]),
            fill="#5e60ce",
            stroke="#1d3557",
            parent_name="body",
        ),
        _PartSpec(
            name="head",
            polygon=_ellipse(10.1, 5.3, 0.95, 0.9),
            fill="#4ea8de",
            stroke="#1d3557",
            parent_name="body",
        ),
        _PartSpec(
            name="beak",
            polygon=Polygon([(10.95, 5.5), (12.3, 5.15), (10.95, 4.85)]),
            fill="#ffb703",
            stroke="#fb8500",
            parent_name="head",
        ),
    ]


def _build_tree() -> list[_PartSpec]:
    return [
        _PartSpec(
            name="trunk",
            polygon=Polygon([(7.3, 1.2), (8.7, 1.2), (8.5, 4.2), (7.5, 4.2)]),
            fill="#8d5524",
            stroke="#582f0e",
        ),
        _PartSpec(
            name="canopy_base",
            polygon=_ellipse(8.0, 5.0, 2.7, 1.6),
            fill="#52b788",
            stroke="#1b4332",
        ),
        _PartSpec(
            name="canopy_top",
            polygon=_ellipse(8.0, 6.6, 1.9, 1.4),
            fill="#40916c",
            stroke="#1b4332",
        ),
    ]


def _build_car() -> list[_PartSpec]:
    return [
        _PartSpec(
            name="chassis",
            polygon=Polygon([(3.2, 2.5), (12.8, 2.5), (12.5, 4.3), (3.5, 4.3)]),
            fill="#e63946",
            stroke="#9d0208",
        ),
        _PartSpec(
            name="cabin",
            polygon=Polygon([(5.0, 4.3), (6.2, 6.0), (10.2, 6.0), (11.4, 4.3)]),
            fill="#a8dadc",
            stroke="#1d3557",
        ),
        _PartSpec(
            name="wheel_left",
            polygon=_ellipse(5.3, 2.4, 0.95, 0.95),
            fill="#343a40",
            stroke="#000000",
        ),
        _PartSpec(
            name="wheel_right",
            polygon=_ellipse(10.7, 2.4, 0.95, 0.95),
            fill="#343a40",
            stroke="#000000",
        ),
    ]


def _build_boat() -> list[_PartSpec]:
    return [
        _PartSpec(
            name="hull",
            polygon=Polygon([(3.5, 3.2), (12.5, 3.2), (11.2, 1.6), (4.8, 1.6)]),
            fill="#b5651d",
            stroke="#582f0e",
        ),
        _PartSpec(
            name="mast",
            polygon=Polygon([(7.8, 3.2), (8.2, 3.2), (8.2, 7.8), (7.8, 7.8)]),
            fill="#6c757d",
            stroke="#343a40",
        ),
        _PartSpec(
            name="sail",
            polygon=Polygon([(8.2, 3.6), (11.8, 3.6), (8.2, 7.6)]),
            fill="#f8f9fa",
            stroke="#495057",
        ),
    ]


def _build_star() -> list[_PartSpec]:
    return [
        _PartSpec(
            name="star",
            polygon=_regular_star(8.0, 4.5, outer_r=3.3, inner_r=1.4, points=5),
            fill="#ffd166",
            stroke="#f77f00",
        )
    ]


def _build_fish() -> list[_PartSpec]:
    return [
        _PartSpec(
            name="body",
            polygon=_ellipse(7.8, 4.5, 3.0, 1.7),
            fill="#ff9f1c",
            stroke="#e76f51",
        ),
        _PartSpec(
            name="tail",
            polygon=Polygon([(4.9, 4.5), (3.0, 6.0), (3.5, 4.5), (3.0, 3.0)]),
            fill="#ffbf69",
            stroke="#e76f51",
        ),
        _PartSpec(
            name="fin_top",
            polygon=Polygon([(7.0, 6.1), (8.3, 7.1), (8.8, 6.0)]),
            fill="#ffbf69",
            stroke="#e76f51",
        ),
        _PartSpec(
            name="eye",
            polygon=_ellipse(9.8, 4.9, 0.35, 0.35),
            fill="#1d3557",
            stroke="#000000",
        ),
    ]


def _build_human() -> list[_PartSpec]:
    return [
        _PartSpec(
            name="torso",
            polygon=Polygon([(7.1, 3.6), (8.9, 3.6), (9.1, 6.0), (6.9, 6.0)]),
            fill="#457b9d",
            stroke="#1d3557",
        ),
        _PartSpec(
            name="head",
            polygon=_ellipse(8.0, 6.95, 0.75, 0.8),
            fill="#f4a261",
            stroke="#8d5524",
            parent_name="torso",
        ),
        _PartSpec(
            name="arm_left",
            polygon=Polygon([(6.9, 5.8), (5.6, 4.2), (6.1, 3.85), (7.1, 5.2)]),
            fill="#e76f51",
            stroke="#9d0208",
            parent_name="torso",
        ),
        _PartSpec(
            name="arm_right",
            polygon=Polygon([(9.1, 5.8), (10.4, 4.2), (9.9, 3.85), (8.9, 5.2)]),
            fill="#e76f51",
            stroke="#9d0208",
            parent_name="torso",
        ),
        _PartSpec(
            name="leg_left",
            polygon=Polygon([(7.2, 3.6), (7.85, 3.6), (7.65, 1.3), (7.0, 1.3)]),
            fill="#2a9d8f",
            stroke="#1d3557",
            parent_name="torso",
        ),
        _PartSpec(
            name="leg_right",
            polygon=Polygon([(8.15, 3.6), (8.8, 3.6), (9.0, 1.3), (8.35, 1.3)]),
            fill="#2a9d8f",
            stroke="#1d3557",
            parent_name="torso",
        ),
    ]


OBJECT_BUILDERS: dict[str, Callable[[], list[_PartSpec]]] = {
    "house": _build_house,
    "bird": _build_bird,
    "tree": _build_tree,
    "car": _build_car,
    "boat": _build_boat,
    "star": _build_star,
    "fish": _build_fish,
    "human": _build_human,
}


def supported_objects() -> tuple[str, ...]:
    """Return the sorted tuple of supported procedural object names."""
    return tuple(sorted(OBJECT_BUILDERS.keys()))


def _parse_prompt_objects(prompt: str) -> list[str]:
    """Extract matching object names from a natural-language user prompt."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(
            "Please enter what you want to make (e.g. "
            + ", ".join(supported_objects())
            + ")."
        )

    tokens = re.findall(r"[a-z]+", prompt.lower())
    matched: list[str] = []
    for token in tokens:
        singular = token[:-1] if token.endswith("s") and token[:-1] in OBJECT_BUILDERS else token
        if singular in OBJECT_BUILDERS and singular not in matched:
            matched.append(singular)

    if not matched:
        raise ValueError(
            f"Could not match a known object in {prompt!r}. "
            f"Try one of: {', '.join(supported_objects())}."
        )
    return matched


def _layout_parts(object_names: list[str]) -> list[tuple[str, _PartSpec]]:
    """Arrange one or more objects cleanly inside the 16:9 (0, 0, 16, 9) artboard."""
    if len(object_names) == 1:
        obj = object_names[0]
        return [(obj, part) for part in OBJECT_BUILDERS[obj]()]

    # Arrange multiple requested objects side-by-side in equal horizontal slots.
    slot_width = 16.0 / len(object_names)
    laid_out: list[tuple[str, _PartSpec]] = []
    for idx, obj in enumerate(object_names):
        parts = OBJECT_BUILDERS[obj]()
        scale = min(0.85, (slot_width * 0.85) / 10.0)
        slot_center_x = slot_width * (idx + 0.5)
        for part in parts:
            scaled = affinity.scale(part.polygon, xfact=scale, yfact=scale, origin=(8.0, 4.5))
            shifted = affinity.translate(scaled, xoff=slot_center_x - 8.0, yoff=0.0)
            laid_out.append(
                (
                    obj,
                    _PartSpec(
                        name=f"{obj}_{part.name}",
                        polygon=shifted,
                        fill=part.fill,
                        stroke=part.stroke,
                        fill_opacity=part.fill_opacity,
                        parent_name=f"{obj}_{part.parent_name}" if part.parent_name else None,
                    ),
                )
            )
    return laid_out


def _snap_polygon_to_points(
    polygon: Polygon,
    tree: cKDTree,
    points: np.ndarray,
) -> tuple[Polygon | None, list[int]]:
    """Snap a template polygon's vertices onto the nearest actual dots in ``points``.

    Returns the snapped valid Polygon (or None if fewer than 3 unique dots remain)
    and the ordered list of dot indices forming its boundary ring.
    """
    ext_coords = np.asarray(polygon.exterior.coords[:-1], dtype=np.float64)
    if ext_coords.shape[0] < 3:
        return None, []

    _, nearest_indices = tree.query(ext_coords)

    # Deduplicate consecutive identical snapped dot indices while preserving order.
    ring_indices: list[int] = []
    for raw_idx in nearest_indices:
        idx = int(raw_idx)
        if not ring_indices or ring_indices[-1] != idx:
            ring_indices.append(idx)
    if len(ring_indices) > 1 and ring_indices[0] == ring_indices[-1]:
        ring_indices.pop()

    if len(ring_indices) < 3:
        return None, []

    snapped_coords = points[ring_indices]
    candidate = Polygon(snapped_coords)
    if candidate.is_empty or candidate.area <= 0.0:
        return None, []
    if not candidate.is_valid:
        repaired = shapely.make_valid(candidate)
        if isinstance(repaired, Polygon) and not repaired.is_empty and repaired.is_valid:
            return repaired, ring_indices
        if isinstance(repaired, MultiPolygon) and not repaired.is_empty:
            largest = max(repaired.geoms, key=lambda g: g.area)
            if isinstance(largest, Polygon) and largest.is_valid and largest.area > 0.0:
                return largest, ring_indices
        return None, []

    return candidate, ring_indices


def build_object_on_point_set(
    prompt: str,
    base_points: PointSet,
    *,
    neighbor_k: int = 4,
) -> tuple[ClusterResult, NeighborGraph, list[Shape]]:
    """Map a user prompt onto ``base_points`` by snapping shapes directly to the dots.

    Every shape vertex and boundary edge connects actual dots from ``base_points``.

    Args:
        prompt: User description (e.g. ``"house"``, ``"draw a bird"``, ``"house and tree"``).
        base_points: Base ``PointSet`` (typically a structured dot grid).
        neighbor_k: Kept for API compatibility.

    Returns:
        Tuple of ``(ClusterResult, NeighborGraph, list[Shape])`` where background dots
        are preserved as ``NOISE_LABEL`` (-1) and each object part forms a labeled
        cluster, dot-to-dot boundary edges, and styled ``Shape``.
    """
    if not isinstance(base_points, PointSet):
        raise TypeError(
            f"Expected a PointSet instance, got {type(base_points).__name__}."
        )

    object_names = _parse_prompt_objects(prompt)
    laid_out_parts = _layout_parts(object_names)

    labels = np.full(len(base_points), NOISE_LABEL, dtype=np.int64)
    shapes: list[Shape] = []
    raw_edge_pairs: list[tuple[int, int]] = []

    pts = base_points.points
    tree = cKDTree(pts) if len(pts) >= 3 else None

    for part_idx, (obj_name, part) in enumerate(laid_out_parts):
        part_poly = part.polygon
        ring_indices: list[int] = []

        if tree is not None:
            snapped_poly, snapped_indices = _snap_polygon_to_points(
                part.polygon,
                tree,
                pts,
            )
            if snapped_poly is not None:
                part_poly = snapped_poly
                ring_indices = snapped_indices

            inside_mask = shapely.contains_xy(part_poly, pts[:, 0], pts[:, 1])
            labels[inside_mask] = part_idx
            for dot_idx in ring_indices:
                labels[dot_idx] = part_idx

            # Connect consecutive boundary dots (dot-to-dot perimeter edges).
            if len(ring_indices) >= 2:
                for i in range(len(ring_indices)):
                    u = ring_indices[i]
                    v = ring_indices[(i + 1) % len(ring_indices)]
                    if u != v:
                        raw_edge_pairs.append((min(u, v), max(u, v)))

        child_names = tuple(
            p.name for _, p in laid_out_parts if p.parent_name == part.name
        )
        ring_coords = np.asarray(part_poly.exterior.coords[:-1], dtype=np.float64)
        shapes.append(
            Shape(
                geometry=part_poly,
                shape_id=part.name,
                shape_type=obj_name,
                boundary_points=PointSet(
                    points=ring_coords,
                    coordinate_system=base_points.coordinate_system,
                ),
                parent_id=part.parent_name,
                child_ids=child_names,
                style={
                    "fill": part.fill,
                    "fill_opacity": part.fill_opacity,
                    "stroke": part.stroke,
                    "stroke_width": 2.0,
                },
                metadata={"layer": obj_name, "part": part.name},
            )
        )

    if raw_edge_pairs:
        unique_edges = np.unique(np.asarray(raw_edge_pairs, dtype=np.int64), axis=0)
        deltas = pts[unique_edges[:, 1]] - pts[unique_edges[:, 0]]
        edge_dists = np.hypot(deltas[:, 0], deltas[:, 1]).astype(np.float64)
    else:
        unique_edges = np.empty((0, 2), dtype=np.int64)
        edge_dists = np.empty(0, dtype=np.float64)

    cluster_result = ClusterResult(
        point_set=base_points,
        labels=labels,
        metadata={"method": "procedural_prompt", "prompt": prompt, "objects": object_names},
    )
    neighbor_graph = NeighborGraph(
        point_set=base_points,
        edges=unique_edges,
        distances=edge_dists,
        metadata={"method": "dot_snapped_boundary", "k": neighbor_k},
    )
    return cluster_result, neighbor_graph, shapes


def build_scene_from_prompt(
    prompt: str,
    base_points: PointSet,
    *,
    neighbor_k: int = 4,
) -> Scene:
    """Build a hierarchical ``Scene`` from a prompt mapped onto ``base_points``."""
    clusters, _, shapes = build_object_on_point_set(
        prompt,
        base_points,
        neighbor_k=neighbor_k,
    )
    return Scene(
        shapes=tuple(shapes),
        original_point_set=base_points,
        derived_point_sets={"clustered": clusters.to_labeled_point_set()},
        settings={"prompt": prompt, "neighbor_k": neighbor_k},
        metadata={"method": "procedural_scene"},
    )
