"""2D-to-3D polygon extrusion and triangle mesh validation (Phase 10 research)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely.geometry import Polygon

from engine.data.shape import Shape


@dataclass(frozen=True)
class TriangleMesh:
    """Immutable 3D triangle mesh with topology and geometry validation.

    Attributes:
        vertices: Read-only ``(V, 3)`` float64 array of 3D coordinates.
        faces: Read-only ``(F, 3)`` int64 array of vertex indices per triangle.
        metadata: Dictionary of extrusion and authored-depth parameters.
    """

    vertices: NDArray[np.float64]
    faces: NDArray[np.int64]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        verts = np.asarray(self.vertices, dtype=np.float64)
        if verts.ndim != 2 or verts.shape[1] != 3:
            raise ValueError(f"vertices must have shape (V, 3), got {verts.shape}.")
        if not np.isfinite(verts).all():
            raise ValueError("vertices must contain only finite coordinates.")

        tris = np.asarray(self.faces, dtype=np.int64)
        if tris.ndim != 2 or tris.shape[1] != 3:
            raise ValueError(f"faces must have shape (F, 3), got {tris.shape}.")
        if tris.size > 0 and (np.min(tris) < 0 or np.max(tris) >= verts.shape[0]):
            raise ValueError("faces contain out-of-range vertex indices.")

        verts_copy = verts.copy()
        verts_copy.flags.writeable = False
        tris_copy = tris.copy()
        tris_copy.flags.writeable = False

        object.__setattr__(self, "vertices", verts_copy)
        object.__setattr__(self, "faces", tris_copy)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def face_count(self) -> int:
        return int(self.faces.shape[0])

    @property
    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Return ``((min_x, min_y, min_z), (max_x, max_y, max_z))``."""
        if self.vertex_count == 0:
            return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        mins = np.min(self.vertices, axis=0)
        maxs = np.max(self.vertices, axis=0)
        return (
            (float(mins[0]), float(mins[1]), float(mins[2])),
            (float(maxs[0]), float(maxs[1]), float(maxs[2])),
        )

    def signed_volume(self) -> float:
        """Compute signed mesh volume (positive for outward-facing closed manifolds)."""
        if self.face_count == 0:
            return 0.0
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)

    def is_watertight_manifold(self) -> bool:
        """Return True if every directed edge (a, b) has exactly one opposite (b, a)."""
        if self.face_count == 0:
            return False
        directed_edges: dict[tuple[int, int], int] = {}
        for a, b, c in self.faces:
            for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                if u == v:
                    return False
                key = (u, v)
                directed_edges[key] = directed_edges.get(key, 0) + 1

        for (u, v), count in directed_edges.items():
            if count != 1 or directed_edges.get((v, u), 0) != 1:
                return False
        return True

    def save_obj(self, path: str | Path) -> Path:
        """Export the triangle mesh to a Wavefront ``.obj`` file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = ["# PointArt Engine 3D Extruded Mesh"]
        for vx, vy, vz in self.vertices:
            lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
        for a, b, c in self.faces:
            lines.append(f"f {int(a) + 1} {int(b) + 1} {int(c) + 1}")
        with target.open("w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        return target


def _triangulate_polygon_2d(polygon: Polygon) -> list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
    """Triangulate a 2D Polygon (with optional holes) into CCW 2D triangles."""
    tri_collection = shapely.constrained_delaunay_triangles(polygon)
    triangles: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = []

    for geom in tri_collection.geoms:
        if not isinstance(geom, Polygon) or geom.is_empty:
            continue
        coords = list(geom.exterior.coords[:-1])
        if len(coords) != 3:
            continue
        p0, p1, p2 = (float(coords[0][0]), float(coords[0][1])), (
            float(coords[1][0]),
            float(coords[1][1]),
        ), (float(coords[2][0]), float(coords[2][1]))
        # Ensure CCW orientation in 2D
        cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        if abs(cross) <= 1e-12:
            continue
        if cross < 0:
            p1, p2 = p2, p1
        triangles.append((p0, p1, p2))

    return triangles


def _extrude_single_polygon(
    polygon: Polygon,
    *,
    depth: float,
    z_offset: float,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Extrude one Shapely Polygon into welded 3D vertices and triangle indices."""
    vertices: list[tuple[float, float, float]] = []
    vertex_lookup: dict[tuple[float, float, float], int] = {}
    faces: list[tuple[int, int, int]] = []

    weld_tol = 1e-6

    def _get_idx(x: float, y: float, z: float) -> int:
        key = (int(round(x / weld_tol)), int(round(y / weld_tol)), int(round(z / weld_tol)))
        existing = vertex_lookup.get(key)
        if existing is not None:
            return existing
        idx = len(vertices)
        vertices.append((float(x), float(y), float(z)))
        vertex_lookup[key] = idx
        return idx

    z_back = float(z_offset)
    z_front = float(z_offset + depth)

    # 1. Front (+Z) and Back (-Z) caps
    for p0, p1, p2 in _triangulate_polygon_2d(polygon):
        f0 = _get_idx(p0[0], p0[1], z_front)
        f1 = _get_idx(p1[0], p1[1], z_front)
        f2 = _get_idx(p2[0], p2[1], z_front)
        faces.append((f0, f1, f2))

        b0 = _get_idx(p0[0], p0[1], z_back)
        b1 = _get_idx(p1[0], p1[1], z_back)
        b2 = _get_idx(p2[0], p2[1], z_back)
        faces.append((b0, b2, b1))

    # 2. Side walls along exterior (CCW) and interior holes (CW)
    oriented = shapely.geometry.polygon.orient(polygon, sign=1.0)
    rings = [list(oriented.exterior.coords)] + [
        list(hole.coords) for hole in oriented.interiors
    ]
    for ring in rings:
        for i in range(len(ring) - 1):
            x0, y0 = float(ring[i][0]), float(ring[i][1])
            x1, y1 = float(ring[i + 1][0]), float(ring[i + 1][1])
            if math.isclose(x0, x1, abs_tol=1e-9) and math.isclose(y0, y1, abs_tol=1e-9):
                continue
            b0 = _get_idx(x0, y0, z_back)
            b1 = _get_idx(x1, y1, z_back)
            f1 = _get_idx(x1, y1, z_front)
            f0 = _get_idx(x0, y0, z_front)
            faces.append((b0, b1, f1))
            faces.append((b0, f1, f0))

    return vertices, faces


def extrude_shape_to_mesh(
    shape: Shape,
    *,
    depth: float = 1.0,
    z_offset: float = 0.0,
) -> TriangleMesh:
    """Extrude a closed 2D Shape into a validated 3D TriangleMesh using authored depth.

    Args:
        shape: Validated 2D ``Shape`` to extrude.
        depth: Positive extrusion thickness along +Z (> 0).
        z_offset: Base Z position of the back face.

    Returns:
        A validated ``TriangleMesh`` with front/back caps and side walls.
    """
    if not isinstance(shape, Shape):
        raise TypeError(f"Expected a Shape instance, got {type(shape).__name__}.")
    if (
        isinstance(depth, bool)
        or not isinstance(depth, (int, float))
        or not math.isfinite(depth)
        or depth <= 0
    ):
        raise ValueError(f"depth must be a positive finite number, got {depth!r}.")
    if (
        isinstance(z_offset, bool)
        or not isinstance(z_offset, (int, float))
        or not math.isfinite(z_offset)
    ):
        raise ValueError(f"z_offset must be a finite number, got {z_offset!r}.")

    all_vertices: list[tuple[float, float, float]] = []
    all_faces: list[tuple[int, int, int]] = []

    for poly in shape.polygons():
        offset = len(all_vertices)
        verts, faces = _extrude_single_polygon(
            poly,
            depth=float(depth),
            z_offset=float(z_offset),
        )
        all_vertices.extend(verts)
        all_faces.extend((a + offset, b + offset, c + offset) for a, b, c in faces)

    return TriangleMesh(
        vertices=np.asarray(all_vertices, dtype=np.float64),
        faces=np.asarray(all_faces, dtype=np.int64),
        metadata={
            "shape_id": shape.shape_id,
            "depth": float(depth),
            "z_offset": float(z_offset),
        },
    )


def merge_triangle_meshes(
    meshes: list[TriangleMesh] | tuple[TriangleMesh, ...],
    *,
    metadata: dict[str, Any] | None = None,
) -> TriangleMesh:
    """Concatenate multiple validated TriangleMeshes into one multi-body mesh."""
    non_empty = [m for m in meshes if m.vertex_count > 0 and m.face_count > 0]
    if not non_empty:
        raise ValueError("Cannot merge empty mesh list.")
    vert_chunks: list[NDArray[np.float64]] = []
    face_chunks: list[NDArray[np.int64]] = []
    offset = 0
    for mesh in non_empty:
        vert_chunks.append(mesh.vertices)
        face_chunks.append(mesh.faces + offset)
        offset += mesh.vertex_count
    return TriangleMesh(
        vertices=np.vstack(vert_chunks),
        faces=np.vstack(face_chunks),
        metadata=dict(metadata) if metadata else {"merged_parts": len(non_empty)},
    )
