"""Parametric 2D-to-3D print generators: Flat Extrusion, Cookie Cutter, Keychain / Sign."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import shapely
from shapely import affinity
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from engine.data.shape import Shape
from engine.geometry.extrusion_3d import (
    TriangleMesh,
    extrude_shape_to_mesh,
    merge_triangle_meshes,
)

SUPPORTED_3D_PRESETS: tuple[str, ...] = ("keychain_sign", "cookie_cutter", "flat_extrusion")


@dataclass(frozen=True)
class Fabrication3DResult:
    """Combined 3D printable mesh plus per-part watertightness telemetry."""

    mesh: TriangleMesh
    parts: list[TriangleMesh] = field(default_factory=list)
    preset: str = "flat_extrusion"
    all_watertight: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


def _to_valid_polygons(geom: Any) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    candidate = geom if geom.is_valid else shapely.make_valid(geom)
    if isinstance(candidate, Polygon):
        return [candidate] if not candidate.is_empty and candidate.area > 1e-4 else []
    out: list[Polygon] = []
    if isinstance(candidate, MultiPolygon) or hasattr(candidate, "geoms"):
        for sub in candidate.geoms:
            out.extend(_to_valid_polygons(sub))
    return out


def _scale_shapes_to_mm(
    cut_shapes: Sequence[Shape],
    engrave_shapes: Sequence[Shape],
    *,
    target_width_mm: float,
    simplify_mm: float = 0.08,
) -> tuple[list[Polygon], list[Polygon]]:
    """Scale CUT and ENGRAVE geometries uniformly to ``target_width_mm`` anchored at (0, 0)."""
    if target_width_mm <= 0.0 or not math.isfinite(target_width_mm):
        raise ValueError(f"target_width_mm must be > 0, got {target_width_mm!r}.")
    if not cut_shapes:
        raise ValueError("At least one closed CUT shape is required for 3D generation.")

    cut_union = unary_union([p for s in cut_shapes for p in s.polygons()])
    min_x, min_y, max_x, _ = cut_union.bounds
    raw_w = max(max_x - min_x, 1e-9)
    scale = float(target_width_mm) / raw_w

    def _xform(geom: Any) -> list[Polygon]:
        moved = affinity.translate(geom, xoff=-min_x, yoff=-min_y)
        scaled = affinity.scale(moved, xfact=scale, yfact=scale, origin=(0.0, 0.0))
        if simplify_mm > 0.0:
            scaled = scaled.simplify(simplify_mm, preserve_topology=True)
        return _to_valid_polygons(scaled)

    scaled_cut = _xform(cut_union)
    scaled_engrave: list[Polygon] = []
    for s in engrave_shapes:
        # Skip thousands of tiny halftone dots for solid extrusion stability
        if s.shape_type == "halftone_dot":
            continue
        for p in s.polygons():
            scaled_engrave.extend(_xform(p))
    return scaled_cut, scaled_engrave


def _extrude_poly_part(
    poly: Polygon,
    *,
    part_id: str,
    depth: float,
    z_offset: float,
) -> list[TriangleMesh]:
    """Extrude a polygon into watertight mesh part(s), repairing pinch vertices if needed."""
    mesh = extrude_shape_to_mesh(Shape(geometry=poly, shape_id=part_id), depth=depth, z_offset=z_offset)
    if mesh.is_watertight_manifold():
        return [mesh]

    # Repair zero-width pinch/kissing vertices (from raster pixel corners) via rounded opening.
    for eps in (0.02, 0.05, 0.12):
        cleaned = _to_valid_polygons(
            poly.buffer(-eps, join_style=1, quad_segs=6).buffer(eps, join_style=1, quad_segs=6)
        )
        if not cleaned:
            continue
        repaired_parts = [
            extrude_shape_to_mesh(
                Shape(geometry=p, shape_id=f"{part_id}_{i}" if len(cleaned) > 1 else part_id),
                depth=depth,
                z_offset=z_offset,
            )
            for i, p in enumerate(cleaned)
        ]
        if repaired_parts and all(m.is_watertight_manifold() for m in repaired_parts):
            return repaired_parts
    return [mesh]


def build_fabrication_3d(
    cut_shapes: Sequence[Shape],
    engrave_shapes: Sequence[Shape] = (),
    *,
    preset: str = "keychain_sign",
    target_width_mm: float = 70.0,
    base_height_mm: float = 2.5,
    relief_height_mm: float = 1.6,
    blade_height_mm: float = 14.0,
    wall_mm: float = 1.2,
    flange_mm: float = 3.5,
    margin_mm: float = 2.0,
    add_keyring_hole: bool = True,
    keyring_radius_mm: float = 2.2,
) -> Fabrication3DResult:
    """Build a physically scaled, build-plate-ready 3D printable mesh in millimeters.

    Presets:
      - ``"flat_extrusion"``: Extrudes ``cut_shapes`` straight up from ``z=0``.
      - ``"cookie_cutter"``: Sharp cutting blade (``wall_mm``) + wider handle flange rim.
      - ``"keychain_sign"``: Solid base plate (``margin_mm`` bleed) + optional keyring
        tab hole + raised ``engrave_shapes`` relief for multi-color filament swap.
    """
    if preset not in SUPPORTED_3D_PRESETS:
        raise ValueError(f"Unsupported preset {preset!r}; expected {SUPPORTED_3D_PRESETS}.")

    scaled_cut, scaled_engrave = _scale_shapes_to_mm(
        cut_shapes,
        engrave_shapes,
        target_width_mm=target_width_mm,
    )
    if not scaled_cut:
        raise ValueError("Scaled CUT geometry is empty.")

    cut_geom = unary_union(scaled_cut)
    parts: list[TriangleMesh] = []

    if preset == "flat_extrusion":
        for idx, poly in enumerate(_to_valid_polygons(cut_geom)):
            parts.extend(
                _extrude_poly_part(
                    poly,
                    part_id=f"flat_{idx}",
                    depth=max(0.4, float(base_height_mm)),
                    z_offset=0.0,
                )
            )

    elif preset == "cookie_cutter":
        # Strip interior holes so cutter blade traces the outer silhouette cleanly.
        outer_shell = unary_union([Polygon(p.exterior) for p in _to_valid_polygons(cut_geom)])
        outer_wall = outer_shell.buffer(float(wall_mm), join_style=1, quad_segs=16)
        blade_geom = outer_wall.difference(outer_shell)
        flange_outer = outer_wall.buffer(float(flange_mm), join_style=1, quad_segs=16)
        flange_geom = flange_outer.difference(outer_wall)

        for idx, poly in enumerate(_to_valid_polygons(blade_geom)):
            parts.extend(
                _extrude_poly_part(
                    poly,
                    part_id=f"blade_{idx}",
                    depth=max(4.0, float(blade_height_mm)),
                    z_offset=0.0,
                )
            )
        for idx, poly in enumerate(_to_valid_polygons(flange_geom)):
            parts.extend(
                _extrude_poly_part(
                    poly,
                    part_id=f"flange_{idx}",
                    depth=max(1.2, float(base_height_mm)),
                    z_offset=0.0,
                )
            )

    elif preset == "keychain_sign":
        base_geom = cut_geom.buffer(max(0.0, float(margin_mm)), join_style=1, quad_segs=16)
        if add_keyring_hole and keyring_radius_mm > 0.0:
            min_x, min_y, max_x, max_y = base_geom.bounds
            cx = (min_x + max_x) * 0.5
            tab_r = float(keyring_radius_mm) + 2.2
            tab_center = (cx, max_y + float(keyring_radius_mm) * 0.7)
            tab = Point(tab_center).buffer(tab_r, quad_segs=16)
            hole = Point(tab_center).buffer(float(keyring_radius_mm), quad_segs=16)
            base_geom = unary_union([base_geom, tab]).difference(hole)

        for idx, poly in enumerate(_to_valid_polygons(base_geom)):
            parts.extend(
                _extrude_poly_part(
                    poly,
                    part_id=f"base_{idx}",
                    depth=max(0.8, float(base_height_mm)),
                    z_offset=0.0,
                )
            )

        if scaled_engrave:
            relief_geom = unary_union(scaled_engrave).intersection(base_geom)
            for idx, poly in enumerate(_to_valid_polygons(relief_geom)):
                if poly.area < 0.25:
                    continue
                parts.extend(
                    _extrude_poly_part(
                        poly,
                        part_id=f"relief_{idx}",
                        depth=max(0.4, float(relief_height_mm)),
                        z_offset=max(0.8, float(base_height_mm)),
                    )
                )

    if not parts:
        raise ValueError(f"3D generation produced no valid geometry for preset '{preset}'.")

    all_wt = all(p.is_watertight_manifold() for p in parts)
    combined = merge_triangle_meshes(
        parts,
        metadata={
            "preset": preset,
            "target_width_mm": float(target_width_mm),
            "part_count": len(parts),
            "all_watertight": all_wt,
        },
    )
    return Fabrication3DResult(
        mesh=combined,
        parts=parts,
        preset=preset,
        all_watertight=all_wt,
        metadata=dict(combined.metadata),
    )
