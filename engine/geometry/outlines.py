"""Vector outline extraction from 2D images into editable dot-connected paths."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

from engine.data.point_set import DEFAULT_COORDINATE_SYSTEM, PointSet
from engine.geometry.triangulation import _prepare_rgb_image


@dataclass(frozen=True)
class OutlinePath:
    """An ordered sequence of editable 2D dots forming an outline or stroke.

    Attributes:
        path_id: Unique identifier for this outline path.
        point_set: Ordered ``PointSet`` of control dots in ``cartesian_2d`` (+Y up).
        closed: True for closed region boundaries; False for open detail strokes.
        stroke_color: RGB color tuple ``(r, g, b)`` for the outline stroke.
        fill_color: Optional RGB color tuple ``(r, g, b)`` for closed region fill.
        layer: Layer name (e.g. ``"regions"``, ``"details"``).
        metadata: Additional extraction metadata.
    """

    path_id: str
    point_set: PointSet
    closed: bool = True
    stroke_color: tuple[int, int, int] = (30, 30, 30)
    fill_color: tuple[int, int, int] | None = None
    layer: str = "outlines"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.path_id or not self.path_id.strip():
            raise ValueError("path_id must be a non-empty string.")
        if not isinstance(self.point_set, PointSet):
            raise TypeError(
                f"point_set must be a PointSet, got {type(self.point_set).__name__}."
            )
        if len(self.point_set) < 2:
            raise ValueError("OutlinePath requires at least 2 points.")
        object.__setattr__(self, "stroke_color", tuple(int(c) for c in self.stroke_color))
        if self.fill_color is not None:
            object.__setattr__(self, "fill_color", tuple(int(c) for c in self.fill_color))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def dot_count(self) -> int:
        """Return the number of editable dots on this outline."""
        return len(self.point_set)

    def move_point(self, vertex_idx: int, new_x: float, new_y: float) -> OutlinePath:
        """Return a new OutlinePath with one dot moved non-destructively."""
        if vertex_idx < 0 or vertex_idx >= len(self.point_set):
            raise IndexError(f"vertex_idx {vertex_idx} out of range.")
        if not (math.isfinite(new_x) and math.isfinite(new_y)):
            raise ValueError("new_x and new_y must be finite numbers.")

        coords = self.point_set.points.copy()
        coords[vertex_idx, 0] = float(new_x)
        coords[vertex_idx, 1] = float(new_y)
        return OutlinePath(
            path_id=self.path_id,
            point_set=PointSet(
                points=coords,
                point_ids=self.point_set.point_ids,
                coordinate_system=self.point_set.coordinate_system,
                metadata=self.point_set.metadata,
            ),
            closed=self.closed,
            stroke_color=self.stroke_color,
            fill_color=self.fill_color,
            layer=self.layer,
            metadata=self.metadata,
        )

    def insert_point(self, after_idx: int, x: float, y: float) -> OutlinePath:
        """Return a new OutlinePath with a control dot inserted after ``after_idx``."""
        if after_idx < 0 or after_idx >= len(self.point_set):
            raise IndexError(f"after_idx {after_idx} out of range.")
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("x and y must be finite numbers.")
        coords = np.insert(
            self.point_set.points,
            after_idx + 1,
            [float(x), float(y)],
            axis=0,
        )
        return OutlinePath(
            path_id=self.path_id,
            point_set=PointSet(
                points=coords,
                coordinate_system=self.point_set.coordinate_system,
                metadata=self.point_set.metadata,
            ),
            closed=self.closed,
            stroke_color=self.stroke_color,
            fill_color=self.fill_color,
            layer=self.layer,
            metadata=self.metadata,
        )

    def remove_point(self, vertex_idx: int) -> OutlinePath | None:
        """Return a new OutlinePath without ``vertex_idx``, or None if < 2 dots remain."""
        if vertex_idx < 0 or vertex_idx >= len(self.point_set):
            raise IndexError(f"vertex_idx {vertex_idx} out of range.")
        if len(self.point_set) <= 2:
            return None
        coords = np.delete(self.point_set.points, vertex_idx, axis=0)
        return OutlinePath(
            path_id=self.path_id,
            point_set=PointSet(
                points=coords,
                coordinate_system=self.point_set.coordinate_system,
                metadata=self.point_set.metadata,
            ),
            closed=self.closed,
            stroke_color=self.stroke_color,
            fill_color=self.fill_color,
            layer=self.layer,
            metadata=self.metadata,
        )


@dataclass(frozen=True)
class OutlineDocument:
    """Collection of editable OutlinePaths reconstructed from a 2D image."""

    paths: tuple[OutlinePath, ...]
    image_size: tuple[int, int]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "paths", tuple(self.paths))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def total_dots(self) -> int:
        """Return total number of editable outline dots across all paths."""
        return sum(p.dot_count for p in self.paths)

    def add_path(self, path: OutlinePath) -> OutlineDocument:
        """Return a new OutlineDocument with ``path`` appended."""
        if not isinstance(path, OutlinePath):
            raise TypeError(f"Expected OutlinePath, got {type(path).__name__}.")
        return OutlineDocument(
            paths=self.paths + (path,),
            image_size=self.image_size,
            metadata=self.metadata,
        )

    def nearest_path_index(self, x: float, y: float) -> int | None:
        """Return the index of the OutlinePath whose dot is closest to ``(x, y)``."""
        if not self.paths:
            return None
        best_idx = 0
        best_dist = float("inf")
        for p_idx, path in enumerate(self.paths):
            pts = path.point_set.points
            d = float(np.min(np.hypot(pts[:, 0] - x, pts[:, 1] - y)))
            if d < best_dist:
                best_dist = d
                best_idx = p_idx
        return best_idx

    def insert_point_near(
        self,
        x: float,
        y: float,
        *,
        max_distance: float = 25.0,
    ) -> tuple[OutlineDocument, bool]:
        """Insert a new dot on the nearest outline segment within ``max_distance``."""
        if not self.paths:
            return self, False

        best_path = -1
        best_seg = -1
        best_proj = (float(x), float(y))
        best_dist = float(max_distance)

        for p_idx, path in enumerate(self.paths):
            pts = path.point_set.points
            count = len(pts)
            limit = count if path.closed else count - 1
            for i in range(limit):
                a = pts[i]
                b = pts[(i + 1) % count]
                ab_x = float(b[0] - a[0])
                ab_y = float(b[1] - a[1])
                ab_len_sq = ab_x * ab_x + ab_y * ab_y
                if ab_len_sq <= 1e-12:
                    t = 0.0
                else:
                    t = max(
                        0.0,
                        min(1.0, ((x - float(a[0])) * ab_x + (y - float(a[1])) * ab_y) / ab_len_sq),
                    )
                px = float(a[0]) + t * ab_x
                py = float(a[1]) + t * ab_y
                dist = math.hypot(x - px, y - py)
                if dist < best_dist:
                    best_dist = dist
                    best_path = p_idx
                    best_seg = i
                    best_proj = (px, py)

        if best_path == -1:
            return self, False

        updated_paths = list(self.paths)
        updated_paths[best_path] = updated_paths[best_path].insert_point(
            best_seg, best_proj[0], best_proj[1]
        )
        return OutlineDocument(
            paths=tuple(updated_paths),
            image_size=self.image_size,
            metadata=self.metadata,
        ), True

    def remove_point_near(
        self,
        x: float,
        y: float,
        *,
        max_distance: float = 20.0,
    ) -> tuple[OutlineDocument, bool]:
        """Remove the nearest dot within ``max_distance`` (dropping 2-dot paths)."""
        if not self.paths:
            return self, False

        best_path = -1
        best_vert = -1
        best_dist = float(max_distance)
        for p_idx, path in enumerate(self.paths):
            pts = path.point_set.points
            dists = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
            v_idx = int(np.argmin(dists))
            if float(dists[v_idx]) < best_dist:
                best_dist = float(dists[v_idx])
                best_path = p_idx
                best_vert = v_idx

        if best_path == -1:
            return self, False

        updated_paths = list(self.paths)
        edited = updated_paths[best_path].remove_point(best_vert)
        if edited is None:
            updated_paths.pop(best_path)
        else:
            updated_paths[best_path] = edited

        return OutlineDocument(
            paths=tuple(updated_paths),
            image_size=self.image_size,
            metadata=self.metadata,
        ), True

    def warp_points(
        self,
        center_x: float,
        center_y: float,
        dx: float,
        dy: float,
        *,
        radius: float = 40.0,
        target_path_index: int | None = None,
    ) -> tuple[OutlineDocument, list[int]]:
        """Move outline dots within ``radius`` using smooth cosine falloff.

        When ``target_path_index`` is provided, only dots on that specific
        ``OutlinePath`` are moved so neighboring features (like face/eyes) stay untouched.
        Returns the updated ``OutlineDocument`` and indices of affected paths.
        """
        if not all(math.isfinite(v) for v in (center_x, center_y, dx, dy, radius)):
            raise ValueError("center_x, center_y, dx, dy, and radius must be finite.")

        updated_paths: list[OutlinePath] = []
        affected_path_indices: list[int] = []

        # If radius <= 0, pick only the single closest dot across allowed paths.
        if radius <= 0.0 and self.paths:
            best_path_idx = -1
            best_vert_idx = -1
            best_dist = float("inf")
            for p_idx, path in enumerate(self.paths):
                if target_path_index is not None and p_idx != target_path_index:
                    continue
                pts = path.point_set.points
                dists = np.hypot(pts[:, 0] - center_x, pts[:, 1] - center_y)
                v_idx = int(np.argmin(dists))
                if float(dists[v_idx]) < best_dist:
                    best_dist = float(dists[v_idx])
                    best_path_idx = p_idx
                    best_vert_idx = v_idx

            for p_idx, path in enumerate(self.paths):
                if p_idx == best_path_idx:
                    pts = path.point_set.points
                    updated_paths.append(
                        path.move_point(
                            best_vert_idx,
                            float(pts[best_vert_idx, 0]) + dx,
                            float(pts[best_vert_idx, 1]) + dy,
                        )
                    )
                    affected_path_indices.append(p_idx)
                else:
                    updated_paths.append(path)
            return OutlineDocument(
                paths=tuple(updated_paths),
                image_size=self.image_size,
                metadata=self.metadata,
            ), affected_path_indices

        for p_idx, path in enumerate(self.paths):
            if target_path_index is not None and p_idx != target_path_index:
                updated_paths.append(path)
                continue
            pts = path.point_set.points
            dists = np.hypot(pts[:, 0] - float(center_x), pts[:, 1] - float(center_y))
            mask = dists < float(radius)
            if np.any(mask):
                weights = 0.5 * (1.0 + np.cos(np.pi * (dists[mask] / float(radius))))
                new_coords = pts.copy()
                new_coords[mask, 0] += float(dx) * weights
                new_coords[mask, 1] += float(dy) * weights
                updated_paths.append(
                    OutlinePath(
                        path_id=path.path_id,
                        point_set=PointSet(
                            points=new_coords,
                            point_ids=path.point_set.point_ids,
                            coordinate_system=path.point_set.coordinate_system,
                            metadata=path.point_set.metadata,
                        ),
                        closed=path.closed,
                        stroke_color=path.stroke_color,
                        fill_color=path.fill_color,
                        layer=path.layer,
                        metadata=path.metadata,
                    )
                )
                affected_path_indices.append(p_idx)
            else:
                updated_paths.append(path)

        return OutlineDocument(
            paths=tuple(updated_paths),
            image_size=self.image_size,
            metadata=self.metadata,
        ), affected_path_indices


def catmull_rom_to_bezier(
    pts: NDArray[np.float64],
    *,
    closed: bool,
    tension: float = 0.5,
) -> list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
    """Convert ordered 2D dots into smooth cubic Bezier segments ``(c1, c2, end)``."""
    n = pts.shape[0]
    if n < 2:
        return []
    if n == 2:
        p1 = (float(pts[1, 0]), float(pts[1, 1]))
        p0 = (float(pts[0, 0]), float(pts[0, 1]))
        seg = [(p0, p1, p1)]
        if closed:
            seg.append((p1, p0, p0))
        return seg

    segments: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = []
    scale = tension / 3.0
    limit = n if closed else n - 1
    for i in range(limit):
        p0 = pts[(i - 1) % n] if closed else pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n] if closed else pts[min(n - 1, i + 2)]

        c1 = p1 + (p2 - p0) * scale
        c2 = p2 - (p3 - p1) * scale
        segments.append(
            (
                (float(c1[0]), float(c1[1])),
                (float(c2[0]), float(c2[1])),
                (float(p2[0]), float(p2[1])),
            )
        )
    return segments


def _resample_polyline_spacing(
    pts: NDArray[np.float64],
    *,
    max_segment_len: float,
    closed: bool,
) -> NDArray[np.float64]:
    """Subdivide long straight segments so editable dots stay evenly spaced along outlines."""
    if pts.shape[0] < 2 or max_segment_len <= 0.0:
        return pts

    result: list[np.ndarray] = []
    count = pts.shape[0]
    limit = count if closed else count - 1
    for i in range(limit):
        p0 = pts[i]
        p1 = pts[(i + 1) % count]
        dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        result.append(p0)
        if dist > max_segment_len:
            steps = int(math.ceil(dist / max_segment_len))
            for s in range(1, steps):
                t = s / float(steps)
                result.append(p0 * (1.0 - t) + p1 * t)
    if not closed:
        result.append(pts[-1])
    return np.asarray(result, dtype=np.float64)


def _quantize_color_regions(
    rgb: NDArray[np.uint8],
    num_regions: int,
    seed: int,
) -> tuple[NDArray[np.int32], NDArray[np.uint8]]:
    """Fast color quantization: fit K-Means on a downsampled proxy, then assign full-res."""
    smoothed = cv2.bilateralFilter(rgb, d=5, sigmaColor=25, sigmaSpace=25)
    lab_full = cv2.cvtColor(smoothed, cv2.COLOR_RGB2LAB)
    height, width = lab_full.shape[:2]

    # Fit K-Means on <= 256px proxy (~20x faster and avoids 100% CPU spikes)
    max_side = max(height, width)
    if max_side > 256:
        scale = 256.0 / float(max_side)
        proxy_w = max(16, int(round(width * scale)))
        proxy_h = max(16, int(round(height * scale)))
        lab_proxy = cv2.resize(lab_full, (proxy_w, proxy_h), interpolation=cv2.INTER_AREA)
    else:
        lab_proxy = lab_full

    proxy_pixels = lab_proxy.reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.5)
    _, _, centers = cv2.kmeans(
        proxy_pixels,
        num_regions,
        None,
        criteria,
        attempts=1,
        flags=cv2.KMEANS_PP_CENTERS,
    )

    # Assign full-resolution pixels to nearest center in memory-bounded chunks
    full_pixels = lab_full.reshape(-1, 3).astype(np.float32)
    n_pixels = full_pixels.shape[0]
    labels_flat = np.empty(n_pixels, dtype=np.int32)
    centers_sq = np.sum(centers * centers, axis=1)[None, :]
    chunk_size = 100_000
    for start in range(0, n_pixels, chunk_size):
        end = min(start + chunk_size, n_pixels)
        chunk = full_pixels[start:end]
        # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c (avoids allocating (chunk, K, 3))
        dists_sq = centers_sq - 2.0 * (chunk @ centers.T)
        labels_flat[start:end] = np.argmin(dists_sq, axis=1)

    label_map = labels_flat.reshape(height, width)

    palette = np.zeros((num_regions, 3), dtype=np.uint8)
    for k in range(num_regions):
        mask = label_map == k
        if np.any(mask):
            palette[k] = np.round(np.mean(rgb[mask], axis=0)).astype(np.uint8)
    return label_map, palette


def image_to_outlines(
    image_or_path: str | Any,
    *,
    num_regions: int = 20,
    detail_tolerance: float = 0.9,
    dot_spacing: float = 10.0,
    min_region_area: float = 20.0,
    include_detail_strokes: bool = True,
    max_dimension: int = 900,
    seed: int = 42,
) -> OutlineDocument:
    """Convert a 2D image into clean, editable dot-connected vector outlines.

    Extracts:
      1. Closed color-region outlines (hair, face, clothes, sky, etc.) sorted back-to-front.
      2. Fine dark/edge detail strokes (eyes, eyebrows, hair strands, line art).

    Args:
        image_or_path: Path to an image file or a 2D/3D NumPy array.
        num_regions: Number of quantized color regions (>= 2).
        detail_tolerance: Douglas-Peucker simplification tolerance in pixels (> 0).
        dot_spacing: Maximum pixel spacing between consecutive editable dots (> 0).
        min_region_area: Minimum contour area in pixels^2 to keep.
        include_detail_strokes: Whether to add fine Canny edge/line strokes on top.
        max_dimension: Resize longest image side to at most this many pixels.
        seed: Deterministic seed for color region clustering.

    Returns:
        An ``OutlineDocument`` containing ordered ``OutlinePath``s ready for editing.
    """
    if isinstance(num_regions, bool) or not isinstance(num_regions, int) or num_regions < 2:
        raise ValueError(f"num_regions must be an integer >= 2, got {num_regions!r}.")
    if detail_tolerance <= 0:
        raise ValueError(f"detail_tolerance must be > 0, got {detail_tolerance!r}.")
    if dot_spacing <= 0:
        raise ValueError(f"dot_spacing must be > 0, got {dot_spacing!r}.")

    rgb = _prepare_rgb_image(image_or_path, max_dimension=max_dimension)
    height, width = rgb.shape[:2]

    # Cap OpenCV worker threads so an i7/laptop CPU is not pegged at 100%.
    prev_threads = cv2.getNumThreads()
    cv2.setNumThreads(2)
    try:
        label_map, palette = _quantize_color_regions(rgb, num_regions=num_regions, seed=seed)
    finally:
        cv2.setNumThreads(prev_threads)

    region_entries: list[tuple[float, OutlinePath]] = []
    for region_idx in range(num_regions):
        mask = (label_map == region_idx).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        fill_rgb = tuple(int(c) for c in palette[region_idx])
        # Use same-color subtle stroke on filled regions so detail strokes stay crisp.
        stroke_rgb = fill_rgb

        for c_idx, contour in enumerate(contours):
            area = float(cv2.contourArea(contour))
            if area < min_region_area:
                continue
            approx = cv2.approxPolyDP(contour, epsilon=float(detail_tolerance), closed=True)
            pts_img = approx.reshape(-1, 2).astype(np.float64)
            if pts_img.shape[0] < 3:
                continue

            pts_img = _resample_polyline_spacing(
                pts_img,
                max_segment_len=float(dot_spacing),
                closed=True,
            )
            pts_cart = pts_img.copy()
            pts_cart[:, 1] = (height - 1.0) - pts_img[:, 1]

            path = OutlinePath(
                path_id=f"region_{region_idx}_{c_idx}",
                point_set=PointSet(
                    points=pts_cart,
                    coordinate_system=DEFAULT_COORDINATE_SYSTEM,
                    metadata={"region_id": region_idx, "area": area},
                ),
                closed=True,
                stroke_color=stroke_rgb,
                fill_color=fill_rgb,
                layer="regions",
            )
            region_entries.append((area, path))

    # Draw largest background regions first, smaller foreground features on top.
    region_entries.sort(key=lambda item: item[0], reverse=True)
    paths: list[OutlinePath] = [item[1] for item in region_entries]

    if include_detail_strokes:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # Difference-of-Gaussians (DoG) + multi-channel LAB Canny for crisp hair/eye/finger lines
        g_fine = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=0.8)
        g_coarse = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=2.0)
        dog = g_coarse - g_fine
        dog_edges = ((dog > 4.5).astype(np.uint8)) * 255

        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        canny_edges = np.zeros(rgb.shape[:2], dtype=np.uint8)
        for ch_idx in (0, 1, 2):
            ch_blur = cv2.GaussianBlur(lab[:, :, ch_idx], (3, 3), 0)
            median_val = float(np.median(ch_blur))
            low = int(max(10, 0.50 * median_val))
            high = int(min(255, max(low + 20, 1.15 * median_val)))
            canny_edges = cv2.bitwise_or(canny_edges, cv2.Canny(ch_blur, low, high))

        combined_edges = cv2.bitwise_or(canny_edges, dog_edges)

        edge_contours, _ = cv2.findContours(
            combined_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        min_arc = max(10.0, dot_spacing * 0.9)
        for e_idx, contour in enumerate(edge_contours):
            arc_len = float(cv2.arcLength(contour, closed=False))
            if arc_len < min_arc:
                continue
            approx = cv2.approxPolyDP(contour, epsilon=float(detail_tolerance), closed=False)
            pts_img = approx.reshape(-1, 2).astype(np.float64)
            if pts_img.shape[0] < 2:
                continue

            pts_img = _resample_polyline_spacing(
                pts_img,
                max_segment_len=float(dot_spacing),
                closed=False,
            )
            pts_cart = pts_img.copy()
            pts_cart[:, 1] = (height - 1.0) - pts_img[:, 1]

            # Sample average color along the stroke
            sx = np.clip(np.round(pts_img[:, 0]).astype(np.int64), 0, width - 1)
            sy = np.clip(np.round(pts_img[:, 1]).astype(np.int64), 0, height - 1)
            mean_col = np.round(np.mean(rgb[sy, sx], axis=0)).astype(np.uint8)
            stroke_rgb = tuple(max(0, int(c * 0.55)) for c in mean_col)

            paths.append(
                OutlinePath(
                    path_id=f"detail_{e_idx}",
                    point_set=PointSet(
                        points=pts_cart,
                        coordinate_system=DEFAULT_COORDINATE_SYSTEM,
                        metadata={"arc_length": arc_len},
                    ),
                    closed=False,
                    stroke_color=stroke_rgb,
                    fill_color=None,
                    layer="details",
                )
            )

    return OutlineDocument(
        paths=tuple(paths),
        image_size=(int(width), int(height)),
        metadata={
            "method": "vector_outlines",
            "num_regions": num_regions,
            "detail_tolerance": float(detail_tolerance),
            "dot_spacing": float(dot_spacing),
        },
    )
