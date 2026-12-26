"""Border-seeded CIELAB background removal + GrabCut subject cutout (zero extra deps)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

from engine.data.shape import Shape
from engine.geometry.boundaries import extract_mask_contours
from engine.geometry.centerline import CenterlineStroke, extract_detail_score_strokes
from engine.geometry.smoothing import simplify_shape
from engine.image.preprocessing import load_sketch_image


@dataclass(frozen=True)
class PhotoCutoutResult:
    """Isolated foreground subject mask, preview image, and CUT/ENGRAVE/SCORE layers."""

    cut_shapes: list[Shape] = field(default_factory=list)
    engrave_shapes: list[Shape] = field(default_factory=list)
    score_strokes: list[CenterlineStroke] = field(default_factory=list)
    mask: NDArray[np.uint8] = field(default_factory=lambda: np.empty((0, 0), dtype=np.uint8))
    preview_rgba: NDArray[np.uint8] = field(
        default_factory=lambda: np.empty((0, 0, 4), dtype=np.uint8)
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


def _prepare_rgb(image_or_path: str | Path | ArrayLike, max_dimension: int) -> NDArray[np.uint8]:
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
    height, width = rgb.shape[:2]
    longest = max(height, width)
    if longest > max_dimension:
        scale = max_dimension / float(longest)
        new_w = max(16, int(round(width * scale)))
        new_h = max(16, int(round(height * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return rgb


def _fit_border_background_distance(rgb: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Fit a robust 2D linear plane to border CIELAB colors and return per-pixel distance."""
    height, width = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Sample top, left, and right border strips (subjects often touch the bottom edge).
    top_h = max(4, int(round(height * 0.06)))
    side_w = max(4, int(round(width * 0.06)))
    border_mask = np.zeros((height, width), dtype=bool)
    border_mask[:top_h, :] = True
    border_mask[:, :side_w] = True
    border_mask[:, width - side_w :] = True

    by, bx = np.nonzero(border_mask)
    # Normalize coordinates to [-1, 1] for numerical stability
    nx = (bx.astype(np.float64) / max(width - 1, 1)) * 2.0 - 1.0
    ny = (by.astype(np.float64) / max(height - 1, 1)) * 2.0 - 1.0
    design = np.column_stack((np.ones_like(nx), nx, ny))

    yy, xx = np.mgrid[0:height, 0:width]
    grid_x = (xx.astype(np.float64) / max(width - 1, 1)) * 2.0 - 1.0
    grid_y = (yy.astype(np.float64) / max(height - 1, 1)) * 2.0 - 1.0

    # Two-pass trimmed least squares per channel ignores occasional subject pixels on borders.
    dist_sq = np.zeros((height, width), dtype=np.float32)
    channel_weights = (1.0, 1.35, 1.35)  # boost chroma a*/b* to separate white fur from sky
    for ch_idx, weight in enumerate(channel_weights):
        vals = lab[by, bx, ch_idx].astype(np.float64)
        coeffs, _, _, _ = np.linalg.lstsq(design, vals, rcond=None)
        pred = design @ coeffs
        residuals = np.abs(vals - pred)
        cutoff = max(np.percentile(residuals, 80), 4.0)
        inliers = residuals <= cutoff
        if np.sum(inliers) >= 12:
            coeffs, _, _, _ = np.linalg.lstsq(design[inliers], vals[inliers], rcond=None)

        bg_plane = (coeffs[0] + coeffs[1] * grid_x + coeffs[2] * grid_y).astype(np.float32)
        diff = (lab[:, :, ch_idx] - bg_plane) * weight
        dist_sq += diff * diff

    dist = np.sqrt(dist_sq)
    return cv2.GaussianBlur(dist, (5, 5), 0)


def _segment_foreground_grabcut(
    rgb: NDArray[np.uint8],
    bg_dist: NDArray[np.float32],
    *,
    bg_threshold: float,
    fg_threshold: float,
    grabcut_iters: int = 4,
    keep_largest_only: bool = True,
    min_area_ratio: float = 0.01,
) -> NDArray[np.uint8]:
    """Build a GrabCut seed mask from border CIELAB distance and refine on a fast proxy."""
    height, width = rgb.shape[:2]

    # Run GrabCut on a <= 420px proxy for fast interactive desktop latency.
    max_side = max(height, width)
    if max_side > 420:
        scale = 420.0 / float(max_side)
        pw = max(32, int(round(width * scale)))
        ph = max(32, int(round(height * scale)))
        rgb_small = cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_AREA)
        dist_small = cv2.resize(bg_dist, (pw, ph), interpolation=cv2.INTER_AREA)
    else:
        pw, ph = width, height
        rgb_small = rgb
        dist_small = bg_dist

    # Initialize GrabCut classes: probable background everywhere by default.
    gc_mask = np.full((ph, pw), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[dist_small < (bg_threshold * 0.65)] = cv2.GC_BGD
    gc_mask[dist_small >= bg_threshold] = cv2.GC_PR_FGD

    strong_fg = (dist_small >= fg_threshold).astype(np.uint8)
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    definite_fg = cv2.erode(strong_fg, erode_k, iterations=1)
    gc_mask[definite_fg > 0] = cv2.GC_FGD

    # Ensure outer top/left/right extreme margin is strongly biased as background if distance is low.
    top_pad = max(2, int(round(ph * 0.02)))
    side_pad = max(2, int(round(pw * 0.02)))
    gc_mask[:top_pad, :][dist_small[:top_pad, :] < bg_threshold * 1.4] = cv2.GC_BGD
    gc_mask[:, :side_pad][dist_small[:, :side_pad] < bg_threshold * 1.4] = cv2.GC_BGD
    gc_mask[:, pw - side_pad :][dist_small[:, pw - side_pad :] < bg_threshold * 1.4] = cv2.GC_BGD

    # GrabCut requires at least some FG and BG seed pixels.
    has_bg = np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD))
    has_fg = np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
    if not has_bg or not has_fg:
        fallback = (bg_dist >= bg_threshold).astype(np.uint8) * 255
        return _clean_foreground_mask(fallback, keep_largest_only, min_area_ratio)

    bgr_small = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2BGR)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(
            bgr_small,
            gc_mask,
            None,
            bgd_model,
            fgd_model,
            iterCount=max(1, int(grabcut_iters)),
            mode=cv2.GC_INIT_WITH_MASK,
        )
    except cv2.error:
        fallback = (bg_dist >= bg_threshold).astype(np.uint8) * 255
        return _clean_foreground_mask(fallback, keep_largest_only, min_area_ratio)

    fg_small = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)

    if (pw, ph) != (width, height):
        fg_full = cv2.resize(fg_small, (width, height), interpolation=cv2.INTER_LINEAR)
        fg_mask = (fg_full >= 128).astype(np.uint8) * 255
    else:
        fg_mask = fg_small

    return _clean_foreground_mask(fg_mask, keep_largest_only, min_area_ratio)


def _keep_outer_connected_background(
    fg_mask: NDArray[np.uint8],
    *,
    fill_all_interior_holes: bool = True,
) -> NDArray[np.uint8]:
    """Ensure interior dark parts (e.g. chokers/eyes) cannot turn transparent.

    Only background pixels connected to the top/left/right outer borders remain
    transparent; trapped interior regions are restored to solid foreground.
    """
    if fill_all_interior_holes:
        inv = cv2.bitwise_not(fg_mask)
        num_labels, labels, _, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        if num_labels <= 1:
            return fg_mask
        border_labels = (
            set(np.unique(labels[0, :]))
            | set(np.unique(labels[:, 0]))
            | set(np.unique(labels[:, -1]))
        )
        # Include bottom-border labels that are very large (e.g. open sky behind a centered subject)
        total_pixels = float(fg_mask.size)
        for lbl in np.unique(labels[-1, :]):
            if lbl != 0 and int(np.sum(labels == lbl)) > total_pixels * 0.02:
                border_labels.add(int(lbl))

        out = np.full_like(fg_mask, 255)
        for lbl in border_labels:
            if lbl != 0:
                out[labels == lbl] = 0
        return out
    return fg_mask


def _clean_foreground_mask(
    mask: NDArray[np.uint8],
    keep_largest_only: bool,
    min_area_ratio: float,
    *,
    fill_interior: bool = True,
) -> NDArray[np.uint8]:
    """Remove tiny specks/watermarks, fill interior dark holes, and smooth edges."""
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_med = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_small, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_med, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(cleaned)

    areas = stats[1:, cv2.CC_STAT_AREA]
    total_pixels = float(mask.shape[0] * mask.shape[1])
    min_pixels = max(25.0, total_pixels * float(min_area_ratio))

    out = np.zeros_like(cleaned)
    if keep_largest_only:
        largest_label = 1 + int(np.argmax(areas))
        if stats[largest_label, cv2.CC_STAT_AREA] >= 25:
            out[labels == largest_label] = 255
    else:
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_pixels:
                out[labels == lbl] = 255

    if fill_interior:
        out = _keep_outer_connected_background(out, fill_all_interior_holes=True)

    return out


def _extract_engrave_details(
    rgb: NDArray[np.uint8],
    fg_mask: NDArray[np.uint8],
    *,
    min_area: float,
    simplify_tolerance: float | None,
) -> tuple[list[Shape], NDArray[np.uint8]]:
    """Extract true dark ink/hair/shadow regions inside the subject for ENGRAVE layer.

    Uses HSV Value (max(R, G, B)) instead of grayscale luminance so bright saturated
    colors (like a red suit) are NOT fused into solid black outlines, and avoids heavy
    erosion/opening that would erase thin cartoon borders (helmets, wings, ears).
    """
    value_ch = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 2]
    # Use the full foreground mask (no 5x5 erosion) so outer ink borders remain intact.
    fg_pixels = value_ch[fg_mask > 0]
    if fg_pixels.size < 50:
        return [], np.zeros_like(fg_mask)

    otsu_val, _ = cv2.threshold(
        fg_pixels.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    # Cap cutoff around mid-dark Value (<= 115) so pure black/charcoal ink & hair are kept
    # while bright reds, yellows, skin, and silver shading stay cleanly separated.
    dark_cutoff = min(float(otsu_val), 115.0)
    detail_mask = np.zeros_like(fg_mask)
    detail_mask[(fg_mask > 0) & (value_ch.astype(np.float32) <= dark_cutoff)] = 255

    # Only bridge tiny 1px pinholes; do NOT erode/open thin continuous cartoon outlines.
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    detail_mask = cv2.morphologyEx(detail_mask, cv2.MORPH_CLOSE, k_close, iterations=1)

    res = extract_mask_contours(detail_mask, min_area=max(min_area * 0.5, 25.0), flip_y=True)
    engrave_shapes: list[Shape] = []
    for idx, shape in enumerate(res.shapes):
        processed = (
            simplify_shape(shape, tolerance=simplify_tolerance)
            if simplify_tolerance is not None and simplify_tolerance > 0.0
            else shape
        )
        engrave_shapes.append(
            Shape(
                geometry=processed.geometry,
                shape_id=f"engrave_{idx}",
                shape_type="engrave_detail",
                boundary_points=processed.boundary_points,
                style={"fill": "#1e3a5f", "fill_opacity": 0.14, "stroke": "#1d4ed8", "stroke_width": 1.2},
                metadata={**processed.metadata, "layer": "ENGRAVE"},
            )
        )
    return engrave_shapes, detail_mask


def render_laser_preview(
    result: PhotoCutoutResult,
    *,
    bg_color: tuple[int, int, int] = (248, 248, 245),
    engrave_color: tuple[int, int, int] = (45, 55, 72),
    score_color: tuple[int, int, int] = (60, 72, 92),
    cut_color: tuple[int, int, int] = (200, 30, 30),
    cut_thickness: int = 2,
) -> NDArray[np.uint8]:
    """Render a clean material-sheet preview showing ENGRAVE fills, SCORE lines, and CUT edge."""
    if result.mask.size == 0:
        return np.empty((0, 0, 3), dtype=np.uint8)
    height, width = result.mask.shape[:2]
    canvas = np.empty((height, width, 3), dtype=np.uint8)
    canvas[:, :] = bg_color

    def _to_img_pts(coords: Any) -> NDArray[np.int32]:
        arr = np.asarray(coords, dtype=np.float64).copy()
        arr[:, 1] = (height - 1.0) - arr[:, 1]
        return np.round(arr).astype(np.int32)

    # Paint solid engraved regions respecting holes via even-odd masking
    for shape in result.engrave_shapes:
        for poly in shape.polygons():
            layer_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(layer_mask, [_to_img_pts(poly.exterior.coords)], 255)
            for hole in poly.interiors:
                cv2.fillPoly(layer_mask, [_to_img_pts(hole.coords)], 0)
            canvas[layer_mask > 0] = engrave_color

    # Draw crisp single-line SCORE details (smiles, nose, fingers, lashes)
    for stroke in result.score_strokes:
        cv2.polylines(canvas, [_to_img_pts(stroke.points)], stroke.closed, score_color, 1, cv2.LINE_AA)

    # Draw crisp CUT perimeter line
    for shape in result.cut_shapes:
        for poly in shape.polygons():
            cv2.polylines(canvas, [_to_img_pts(poly.exterior.coords)], True, cut_color, cut_thickness)
            for hole in poly.interiors:
                cv2.polylines(canvas, [_to_img_pts(hole.coords)], True, cut_color, cut_thickness)

    return canvas


def extract_photo_cutout(
    image_or_path: str | Path | ArrayLike,
    *,
    max_dimension: int = 800,
    bg_threshold: float = 12.0,
    fg_threshold: float = 28.0,
    grabcut_iters: int = 4,
    keep_largest_only: bool = True,
    fill_interior: bool = True,
    min_area: float = 120.0,
    simplify_tolerance: float | None = 0.8,
    include_engrave_details: bool = True,
    include_score_lines: bool = True,
    mask_override: ArrayLike | None = None,
    backend_name: str = "cielab_plane_grabcut",
) -> PhotoCutoutResult:
    """Isolate a photo's main subject into CUT + ENGRAVE fabrication vector layers.

    Uses ``mask_override`` when provided (e.g. from the optional local ONNX Smart AI
    Cutout backend); otherwise falls back to a 2D linear CIELAB plane fit over the
    top/left/right borders refined with ``cv2.grabCut`` and outer-connected flood fill.
    """
    if bg_threshold <= 0.0 or fg_threshold <= bg_threshold:
        raise ValueError(
            f"Thresholds must satisfy 0 < bg_threshold < fg_threshold, "
            f"got bg={bg_threshold!r}, fg={fg_threshold!r}."
        )

    rgb = _prepare_rgb(image_or_path, max_dimension=max_dimension)
    height, width = rgb.shape[:2]

    if mask_override is not None:
        raw_mask = np.asarray(mask_override)
        if raw_mask.ndim != 2:
            raise ValueError(f"mask_override must be 2D, got shape {raw_mask.shape}.")
        if raw_mask.shape != (height, width):
            raw_mask = cv2.resize(
                (raw_mask > 0).astype(np.uint8) * 255,
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
        else:
            raw_mask = (raw_mask > 0).astype(np.uint8) * 255
        fg_mask = _clean_foreground_mask(
            raw_mask,
            keep_largest_only=keep_largest_only,
            min_area_ratio=0.005,
            fill_interior=fill_interior,
        )
    else:
        bg_dist = _fit_border_background_distance(rgb)
        fg_mask = _segment_foreground_grabcut(
            rgb,
            bg_dist,
            bg_threshold=float(bg_threshold),
            fg_threshold=float(fg_threshold),
            grabcut_iters=grabcut_iters,
            keep_largest_only=keep_largest_only,
        )
        if fill_interior and int(np.count_nonzero(fg_mask)) > 0:
            fg_mask = _keep_outer_connected_background(fg_mask, fill_all_interior_holes=True)

    warnings: list[str] = []
    if int(np.count_nonzero(fg_mask)) == 0:
        warnings.append("No foreground subject detected. Try lowering sensitivity or using B&W Sketch mode.")
        empty_rgba = np.zeros((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
        empty_rgba[:, :, :3] = rgb
        return PhotoCutoutResult(
            mask=fg_mask,
            preview_rgba=empty_rgba,
            warnings=warnings,
            metadata={"image_size": [int(rgb.shape[1]), int(rgb.shape[0])]},
        )

    cut_res = extract_mask_contours(fg_mask, min_area=min_area, flip_y=True)
    warnings.extend(cut_res.warnings)

    cut_shapes: list[Shape] = []
    for idx, shape in enumerate(cut_res.shapes):
        processed = (
            simplify_shape(shape, tolerance=simplify_tolerance)
            if simplify_tolerance is not None and simplify_tolerance > 0.0
            else shape
        )
        cut_shapes.append(
            Shape(
                geometry=processed.geometry,
                shape_id=f"cut_{idx}",
                shape_type="cut_outline",
                boundary_points=processed.boundary_points,
                style={"fill": "none", "stroke": "#000000", "stroke_width": 2.0},
                metadata={**processed.metadata, "layer": "CUT"},
            )
        )

    engrave_shapes: list[Shape] = []
    engrave_mask: NDArray[np.uint8] | None = None
    if include_engrave_details:
        engrave_shapes, engrave_mask = _extract_engrave_details(
            rgb,
            fg_mask,
            min_area=min_area,
            simplify_tolerance=simplify_tolerance,
        )

    score_strokes: list[CenterlineStroke] = []
    if include_score_lines:
        try:
            score_strokes = extract_detail_score_strokes(
                rgb,
                fg_mask,
                exclude_mask=engrave_mask,
            )
        except ImportError:
            warnings.append(
                "scikit-image is not installed; skipped fine SCORE line tracing."
            )

    rgba = np.empty((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb
    rgba[:, :, 3] = fg_mask

    fg_ratio = float(np.count_nonzero(fg_mask)) / float(fg_mask.size)
    # Detect full-bleed wallpapers/scenes where subject covers nearly the entire canvas.
    touches_all_edges = (
        np.any(fg_mask[0, :] > 0)
        and np.any(fg_mask[-1, :] > 0)
        and np.any(fg_mask[:, 0] > 0)
        and np.any(fg_mask[:, -1] > 0)
    )
    is_full_frame = fg_ratio >= 0.85 or (fg_ratio >= 0.70 and touches_all_edges)
    if is_full_frame:
        warnings.append(
            "Full-frame wallpaper detected (no empty background to cut out). "
            "Tip: keep Cut Margin small (0–2 mm) or use '4. Wood Plaque / Halftone'."
        )

    return PhotoCutoutResult(
        cut_shapes=cut_shapes,
        engrave_shapes=engrave_shapes,
        score_strokes=score_strokes,
        mask=fg_mask,
        preview_rgba=rgba,
        warnings=warnings,
        metadata={
            "method": backend_name,
            "image_size": [int(rgb.shape[1]), int(rgb.shape[0])],
            "foreground_ratio": round(fg_ratio, 4),
            "is_full_frame": bool(is_full_frame),
            "bg_threshold": float(bg_threshold),
            "fg_threshold": float(fg_threshold),
            "cut_count": len(cut_shapes),
            "engrave_count": len(engrave_shapes),
            "score_count": len(score_strokes),
        },
    )
