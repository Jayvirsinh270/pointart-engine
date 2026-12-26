"""Wood Plaque / Halftone laser engraving generator for full-frame photos & wallpapers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray
from shapely.geometry import Point, Polygon

from engine.data.shape import Shape
from engine.geometry.centerline import CenterlineStroke, trace_skeleton_strokes
from engine.image.preprocessing import load_sketch_image


@dataclass(frozen=True)
class WoodPlaqueResult:
    """Laser-ready plaque CUT border, tonal halftone ENGRAVE dots, and sharp SCORE lines."""

    cut_shapes: list[Shape] = field(default_factory=list)
    engrave_shapes: list[Shape] = field(default_factory=list)
    score_strokes: list[CenterlineStroke] = field(default_factory=list)
    preview_rgb: NDArray[np.uint8] = field(
        default_factory=lambda: np.empty((0, 0, 3), dtype=np.uint8)
    )
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def all_layers(self) -> dict[str, list[Shape]]:
        layers: dict[str, list[Shape]] = {}
        if self.cut_shapes:
            layers["CUT"] = self.cut_shapes
        if self.engrave_shapes:
            layers["ENGRAVE"] = self.engrave_shapes
        return layers


def _make_rounded_rect_polygon(
    width: float,
    height: float,
    radius: float,
    *,
    quad_segs: int = 12,
) -> Polygon:
    r = max(0.0, min(radius, width * 0.45, height * 0.45))
    inner = Polygon(
        [
            (r, r),
            (width - r, r),
            (width - r, height - r),
            (r, height - r),
        ]
    )
    return inner.buffer(r, join_style=1, quad_segs=quad_segs) if r > 0.0 else inner


def _prepare_plaque_rgb(
    image_or_path: str | Path | ArrayLike,
    max_dimension: int,
) -> NDArray[np.uint8]:
    if isinstance(image_or_path, (str, Path)):
        rgb = load_sketch_image(image_or_path)
    else:
        arr = np.asarray(image_or_path)
        if arr.ndim == 2:
            rgb = np.stack((arr, arr, arr), axis=-1).astype(np.uint8, copy=False)
        elif arr.ndim == 3 and arr.shape[2] in (3, 4):
            rgb = arr[:, :, :3].astype(np.uint8, copy=False)
        else:
            raise ValueError(f"Expected 2D/3D RGB(A) image, got shape {arr.shape}.")
    if rgb.size == 0:
        raise ValueError("Input image is empty.")
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest > max_dimension:
        scale = max_dimension / float(longest)
        rgb = cv2.resize(
            rgb,
            (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return rgb


def generate_wood_plaque(
    image_or_path: str | Path | ArrayLike,
    *,
    max_dimension: int = 800,
    dot_columns: int = 120,
    corner_radius_ratio: float = 0.045,
    include_score_edges: bool = True,
    hanging_hole: bool = False,
) -> WoodPlaqueResult:
    """Convert a dramatic/full-frame image into a tonal halftone wood-plaque SVG design.

    Applies local contrast equalization (CLAHE) so heavily shadowed regions and bright
    glowing highlights BOTH retain readable tonal detail, converts tone to crisp circular
    halftone dots (area proportional to darkness), extracts sharp single-line SCORE edges,
    and wraps everything inside a clean rounded-rectangle plaque CUT frame.
    """
    if isinstance(dot_columns, bool) or not isinstance(dot_columns, int) or dot_columns < 12:
        raise ValueError(f"dot_columns must be an integer >= 12, got {dot_columns!r}.")

    rgb = _prepare_plaque_rgb(image_or_path, max_dimension=max_dimension)
    height, width = rgb.shape[:2]

    # CLAHE on CIELAB lightness balances crushed dark shadows and blown-out neon glows.
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch = lab[:, :, 0]
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    balanced_l = clahe.apply(l_ch)
    # Mild blend keeps natural brightness hierarchy while rescuing shadowed faces & bright hair.
    toned_l = cv2.addWeighted(l_ch, 0.45, balanced_l, 0.55, 0)
    smooth_l = cv2.GaussianBlur(toned_l, (3, 3), 0).astype(np.float32) / 255.0

    # Build rounded plaque CUT frame (in cartesian_2d: +Y up)
    frame_pad = max(6.0, min(width, height) * 0.03)
    corner_r = min(width, height) * float(corner_radius_ratio)
    plaque_poly = _make_rounded_rect_polygon(float(width), float(height), corner_r)
    if hanging_hole:
        hole_r = max(3.5, min(width, height) * 0.022)
        hole_center = (width * 0.5, height - frame_pad * 1.15 - hole_r * 0.6)
        plaque_poly = plaque_poly.difference(Point(hole_center).buffer(hole_r, quad_segs=16))

    cut_shape = Shape(
        geometry=plaque_poly,
        shape_id="plaque_frame",
        shape_type="plaque_cut",
        style={"fill": "none", "stroke": "#000000", "stroke_width": 2.0},
        metadata={"layer": "CUT"},
    )

    # Sample area-proportional circular halftone dots on a staggered grid (45-deg print look).
    cell_size = (width - 2.0 * frame_pad) / float(dot_columns)
    max_radius = cell_size * 0.39  # keep wood grain breathing even in deep shadows
    min_radius = cell_size * 0.13
    row_step = cell_size * 0.866  # hex/staggered row spacing looks much smoother than square grid
    rows = max(4, int((height - 2.0 * frame_pad) / row_step))

    engrave_shapes: list[Shape] = []
    dot_circles: list[tuple[float, float, float]] = []  # (cx, cy_img, radius)
    for row in range(rows):
        cy_img = frame_pad + (row + 0.5) * row_step
        if cy_img >= height - frame_pad:
            break
        x_offset = (cell_size * 0.5) if (row % 2 == 1) else 0.0
        for col in range(dot_columns):
            cx_img = frame_pad + x_offset + (col + 0.5) * cell_size
            if cx_img >= width - frame_pad:
                continue
            # Average a small patch around each dot center for cleaner facial tone.
            half = max(1, int(round(cell_size * 0.35)))
            x0 = max(0, int(round(cx_img)) - half)
            x1 = min(width, int(round(cx_img)) + half + 1)
            y0 = max(0, int(round(cy_img)) - half)
            y1 = min(height, int(round(cy_img)) + half + 1)
            local_bright = float(np.mean(smooth_l[y0:y1, x0:x1]))
            darkness = max(0.0, min(1.0, 1.0 - local_bright))
            # Lift midtones cleanly so eyes, face, and glowing hair stay airy & readable.
            radius = max_radius * (darkness ** 1.1)
            if radius < min_radius:
                continue
            cy_cart = (height - 1.0) - cy_img
            # Only place dots safely inside the rounded plaque border.
            if not plaque_poly.contains(Point(cx_img, cy_cart)):
                continue
            dot_circles.append((cx_img, cy_img, radius))
            engrave_shapes.append(
                Shape(
                    geometry=Point(cx_img, cy_cart).buffer(radius, quad_segs=6),
                    shape_id=f"dot_{len(engrave_shapes)}",
                    shape_type="halftone_dot",
                    style={"fill": "#2a1c14", "fill_opacity": 0.9, "stroke": "#2a1c14"},
                    metadata={
                        "layer": "ENGRAVE",
                        "circle": [float(cx_img), float(cy_cart), float(radius)],
                    },
                )
            )

    # Crisp single-line edge SCORE layer (preserves eyes, scars, stitches, sword edges)
    score_strokes: list[CenterlineStroke] = []
    if include_score_edges:
        fine = cv2.GaussianBlur(toned_l.astype(np.float32), (0, 0), sigmaX=0.8)
        coarse = cv2.GaussianBlur(toned_l.astype(np.float32), (0, 0), sigmaX=2.6)
        dog = coarse - fine
        edge_mask = ((dog > 8.5).astype(np.uint8)) * 255
        # Keep lines slightly inside the frame pad
        pad_i = max(2, int(round(frame_pad)))
        edge_mask[:pad_i, :] = 0
        edge_mask[height - pad_i :, :] = 0
        edge_mask[:, :pad_i] = 0
        edge_mask[:, width - pad_i :] = 0
        score_res = trace_skeleton_strokes(
            edge_mask,
            min_spur_px=4.0,
            min_stroke_px=10.0,
            bridge_gap_px=3.0,
            flip_y=True,
            layer="SCORE",
        )
        score_strokes = score_res.strokes

    # Render warm birch-wood plaque preview for instant human inspection
    preview = np.empty((height, width, 3), dtype=np.uint8)
    preview[:, :] = (242, 232, 212)  # light cream birch wood sheet
    burn_color = (42, 28, 20)  # espresso laser burn
    score_color = (62, 42, 30)
    cut_color = (175, 38, 30)

    for cx_img, cy_img, r in dot_circles:
        cv2.circle(
            preview,
            (int(round(cx_img)), int(round(cy_img))),
            max(1, int(round(r))),
            burn_color,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )

    for stroke in score_strokes:
        pts_img = stroke.points.copy()
        pts_img[:, 1] = (height - 1.0) - pts_img[:, 1]
        cv2.polylines(
            preview,
            [np.round(pts_img).astype(np.int32)],
            stroke.closed,
            score_color,
            1,
            cv2.LINE_AA,
        )

    border_pts = np.asarray(plaque_poly.exterior.coords, dtype=np.float64).copy()
    border_pts[:, 1] = (height - 1.0) - border_pts[:, 1]
    cv2.polylines(preview, [np.round(border_pts).astype(np.int32)], True, cut_color, 2, cv2.LINE_AA)
    for hole in plaque_poly.interiors:
        h_pts = np.asarray(hole.coords, dtype=np.float64).copy()
        h_pts[:, 1] = (height - 1.0) - h_pts[:, 1]
        cv2.polylines(preview, [np.round(h_pts).astype(np.int32)], True, cut_color, 2, cv2.LINE_AA)

    return WoodPlaqueResult(
        cut_shapes=[cut_shape],
        engrave_shapes=engrave_shapes,
        score_strokes=score_strokes,
        preview_rgb=preview,
        warnings=[],
        metadata={
            "method": "clahe_halftone_plaque",
            "image_size": [int(width), int(height)],
            "dot_columns": int(dot_columns),
            "dot_count": len(dot_circles),
            "score_count": len(score_strokes),
            "hanging_hole": bool(hanging_hole),
        },
    )
