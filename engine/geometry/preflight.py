"""Fabrication preflight checks: duplicates, open-path gaps, specks, and thin walls."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from shapely.geometry import Polygon

from engine.data.shape import Shape
from engine.geometry.centerline import CenterlineStroke


@dataclass(frozen=True)
class PreflightIssue:
    """Single preflight diagnostic warning or error for fabrication review."""

    code: str
    severity: str  # "warning" | "error" | "info"
    message: str
    location: tuple[float, float] | None = None


@dataclass(frozen=True)
class PreflightReport:
    """Aggregated preflight validation findings and repaired geometry metrics."""

    issues: list[PreflightIssue] = field(default_factory=list)
    clean_shapes: list[Shape] = field(default_factory=list)
    clean_strokes: list[CenterlineStroke] = field(default_factory=list)
    duplicate_segments_found: int = 0
    removed_specks: int = 0
    closed_gaps: int = 0
    thin_wall_count: int = 0
    width_mm: float = 0.0
    height_mm: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    def summary_line(self) -> str:
        if not self.issues:
            return (
                f"Preflight OK ({self.width_mm:.1f} x {self.height_mm:.1f} mm) — "
                "no duplicates, specks, or thin walls."
            )
        return (
            f"Preflight: {len(self.issues)} note(s) | "
            f"dupes={self.duplicate_segments_found}, specks={self.removed_specks}, "
            f"gaps={self.closed_gaps}, thin_walls={self.thin_wall_count}"
        )


def _quantized_segment_key(
    p0: tuple[float, float],
    p1: tuple[float, float],
    decimals: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    scale = 10.0**decimals
    a = (int(round(p0[0] * scale)), int(round(p0[1] * scale)))
    b = (int(round(p1[0] * scale)), int(round(p1[1] * scale)))
    return (a, b) if a <= b else (b, a)


def detect_duplicate_segments(
    shapes: Sequence[Shape] = (),
    strokes: Sequence[CenterlineStroke] = (),
    *,
    tolerance: float = 0.01,
) -> tuple[int, list[tuple[float, float]]]:
    """Detect duplicate/overlapping line segments (including reversed A->B vs B->A)."""
    decimals = max(0, min(6, int(round(-math.log10(max(tolerance, 1e-6))))))
    seen: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    dup_locations: list[tuple[float, float]] = []

    def _check_segment(p0: tuple[float, float], p1: tuple[float, float]) -> None:
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) <= tolerance:
            return
        key = _quantized_segment_key(p0, p1, decimals)
        if key in seen:
            dup_locations.append(((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5))
        else:
            seen.add(key)

    for shape in shapes:
        # Halftone dots are distinct circles and never share duplicate line borders.
        if shape.shape_type == "halftone_dot":
            continue
        for poly in shape.polygons():
            ext = list(poly.exterior.coords)
            for i in range(len(ext) - 1):
                _check_segment((float(ext[i][0]), float(ext[i][1])), (float(ext[i + 1][0]), float(ext[i + 1][1])))
            for hole in poly.interiors:
                hc = list(hole.coords)
                for i in range(len(hc) - 1):
                    _check_segment((float(hc[i][0]), float(hc[i][1])), (float(hc[i + 1][0]), float(hc[i + 1][1])))

    for stroke in strokes:
        pts = stroke.points
        count = len(pts)
        limit = count if stroke.closed else count - 1
        for i in range(limit):
            a = pts[i]
            b = pts[(i + 1) % count]
            _check_segment((float(a[0]), float(a[1])), (float(b[0]), float(b[1])))

    return len(dup_locations), dup_locations


def deduplicate_polylines(
    segments: Sequence[tuple[tuple[float, float], tuple[float, float]]],
    *,
    tolerance: float = 0.01,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Remove zero-length and duplicate/reversed segments within ``tolerance``."""
    decimals = max(0, min(6, int(round(-math.log10(max(tolerance, 1e-6))))))
    seen: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    unique: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for p0, p1 in segments:
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) <= tolerance:
            continue
        key = _quantized_segment_key(p0, p1, decimals)
        if key not in seen:
            seen.add(key)
            unique.append((p0, p1))
    return unique


def run_preflight_check(
    *,
    shapes: Sequence[Shape] = (),
    strokes: Sequence[CenterlineStroke] = (),
    target_width_mm: float = 100.0,
    min_speck_area_mm2: float = 0.5,
    min_wall_mm: float = 0.8,
    dup_tolerance_mm: float = 0.01,
    close_gap_tol_mm: float = 0.5,
) -> PreflightReport:
    """Run fabrication preflight checks scaled to physical ``target_width_mm``.

    Checks:
      1. Physical bounding-box readout (``width_mm x height_mm``).
      2. Tiny stray specks below ``min_speck_area_mm2`` (filtered out of ``clean_shapes``).
      3. Duplicate / overlapping line segments (risk of laser double-burn).
      4. Near-closed open ``SCORE`` strokes within ``close_gap_tol_mm`` (flagged/auto-closed).
      5. Thin fragile walls / narrow gaps below ``min_wall_mm`` via Shapely negative buffer.
    """
    issues: list[PreflightIssue] = []
    shape_list = list(shapes)
    stroke_list = list(strokes)

    bounds_list = [s.bounds for s in shape_list]
    for st in stroke_list:
        pts = st.points
        bounds_list.append(
            (float(np.min(pts[:, 0])), float(np.min(pts[:, 1])), float(np.max(pts[:, 0])), float(np.max(pts[:, 1])))
        )

    if not bounds_list:
        return PreflightReport(
            issues=[PreflightIssue("EMPTY", "error", "No shapes or strokes to export.")],
        )

    min_x = min(b[0] for b in bounds_list)
    min_y = min(b[1] for b in bounds_list)
    max_x = max(b[2] for b in bounds_list)
    max_y = max(b[3] for b in bounds_list)
    raw_w = max(max_x - min_x, 1e-9)
    raw_h = max(max_y - min_y, 1e-9)
    scale = float(target_width_mm) / raw_w
    width_mm = float(target_width_mm)
    height_mm = raw_h * scale
    area_scale = scale * scale

    # 1. Remove tiny specks (non-halftone shapes smaller than min_speck_area_mm2)
    clean_shapes: list[Shape] = []
    removed_specks = 0
    thin_wall_count = 0
    for shape in shape_list:
        if shape.shape_type == "halftone_dot":
            clean_shapes.append(shape)
            continue
        area_mm2 = shape.area * area_scale
        if area_mm2 < min_speck_area_mm2:
            removed_specks += 1
            continue
        clean_shapes.append(shape)

        # 2. Fragile / thin-wall check on primary CUT outlines
        if shape.metadata.get("layer", "CUT") == "CUT":
            eroded_tol_raw = (min_wall_mm * 0.5) / scale
            for poly in shape.polygons():
                if not isinstance(poly, Polygon):
                    continue
                shrunk = poly.buffer(-eroded_tol_raw)
                if shrunk.is_empty:
                    thin_wall_count += 1
                    c = poly.centroid
                    issues.append(
                        PreflightIssue(
                            code="THIN_WALL",
                            severity="warning",
                            message=f"'{shape.shape_id}' has features thinner than {min_wall_mm:.2f} mm.",
                            location=(float(c.x), float(c.y)),
                        )
                    )

    if removed_specks > 0:
        issues.append(
            PreflightIssue(
                code="TINY_SPECKS",
                severity="info",
                message=f"Removed {removed_specks} tiny speck(s) smaller than {min_speck_area_mm2:.2f} mm².",
            )
        )

    # 3. Check near-closed open strokes (auto-close if gap <= close_gap_tol_mm)
    clean_strokes: list[CenterlineStroke] = []
    closed_gaps = 0
    gap_tol_raw = float(close_gap_tol_mm) / scale
    for st in stroke_list:
        if not st.closed and len(st.points) >= 3:
            start = st.points[0]
            end = st.points[-1]
            gap = math.hypot(float(end[0] - start[0]), float(end[1] - start[1]))
            if 0.0 < gap <= gap_tol_raw:
                closed_gaps += 1
                clean_strokes.append(
                    CenterlineStroke(
                        stroke_id=st.stroke_id,
                        points=st.points,
                        closed=True,
                        layer=st.layer,
                        metadata={**st.metadata, "auto_closed_gap_mm": round(gap * scale, 3)},
                    )
                )
                continue
        clean_strokes.append(st)

    if closed_gaps > 0:
        issues.append(
            PreflightIssue(
                code="CLOSED_GAPS",
                severity="info",
                message=f"Auto-closed {closed_gaps} near-closed stroke gap(s) (<= {close_gap_tol_mm:.2f} mm).",
            )
        )

    # 4. Duplicate segment check (laser double-burn hazard)
    dup_tol_raw = float(dup_tolerance_mm) / scale
    dup_count, dup_locs = detect_duplicate_segments(
        shapes=clean_shapes,
        strokes=clean_strokes,
        tolerance=dup_tol_raw,
    )
    if dup_count > 0:
        issues.append(
            PreflightIssue(
                code="DUPLICATE_SEGMENTS",
                severity="warning",
                message=f"Detected {dup_count} duplicate/overlapping segment(s) (risk of double-burn).",
                location=dup_locs[0] if dup_locs else None,
            )
        )

    return PreflightReport(
        issues=issues,
        clean_shapes=clean_shapes,
        clean_strokes=clean_strokes,
        duplicate_segments_found=dup_count,
        removed_specks=removed_specks,
        closed_gaps=closed_gaps,
        thin_wall_count=thin_wall_count,
        width_mm=width_mm,
        height_mm=height_mm,
        metadata={
            "scale_mm_per_unit": scale,
            "duplicate_locations": dup_locs[:50],
        },
    )
