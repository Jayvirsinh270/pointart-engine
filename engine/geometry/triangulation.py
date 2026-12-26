"""Detail-aware point sampling and Delaunay PointMesh reconstruction from 2D images."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import Delaunay

from engine.data.point_set import DEFAULT_COORDINATE_SYSTEM, PointSet
from engine.image.preprocessing import load_sketch_image


@dataclass(frozen=True)
class PointMesh:
    """Immutable 2D Delaunay triangle mesh anchored to a PointSet.

    Moving any point in ``point_set`` updates the geometry of all connected
    triangles while preserving triangle connectivity and sampled colors.

    Attributes:
        point_set: Vertex ``PointSet`` in ``cartesian_2d`` coordinates (+Y upward).
        triangles: Read-only ``(T, 3)`` int64 array of vertex indices.
        face_colors: Read-only ``(T, 3)`` uint8 RGB colors for each triangle.
        point_colors: Read-only ``(N, 3)`` uint8 RGB colors for each vertex.
        image_size: ``(width, height)`` of the source image in pixels.
        metadata: Reconstruction parameters.
    """

    point_set: PointSet
    triangles: NDArray[np.int64]
    face_colors: NDArray[np.uint8]
    point_colors: NDArray[np.uint8]
    image_size: tuple[int, int]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.point_set, PointSet):
            raise TypeError(
                f"point_set must be a PointSet, got {type(self.point_set).__name__}."
            )

        tris = np.asarray(self.triangles, dtype=np.int64)
        if tris.ndim != 2 or tris.shape[1] != 3:
            raise ValueError(f"triangles must have shape (T, 3), got {tris.shape}.")
        if tris.size > 0 and (np.min(tris) < 0 or np.max(tris) >= len(self.point_set)):
            raise ValueError("triangles contain out-of-range vertex indices.")

        f_colors = np.asarray(self.face_colors, dtype=np.uint8)
        if f_colors.shape != (tris.shape[0], 3):
            raise ValueError(
                f"face_colors must have shape ({tris.shape[0]}, 3), got {f_colors.shape}."
            )

        p_colors = np.asarray(self.point_colors, dtype=np.uint8)
        if p_colors.shape != (len(self.point_set), 3):
            raise ValueError(
                f"point_colors must have shape ({len(self.point_set)}, 3), got {p_colors.shape}."
            )

        if len(self.image_size) != 2 or self.image_size[0] <= 0 or self.image_size[1] <= 0:
            raise ValueError(
                f"image_size must be (width, height) > 0, got {self.image_size!r}."
            )

        tris_copy = tris.copy()
        tris_copy.flags.writeable = False
        f_copy = f_colors.copy()
        f_copy.flags.writeable = False
        p_copy = p_colors.copy()
        p_copy.flags.writeable = False

        object.__setattr__(self, "triangles", tris_copy)
        object.__setattr__(self, "face_colors", f_copy)
        object.__setattr__(self, "point_colors", p_copy)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def triangle_count(self) -> int:
        """Return the number of triangles in the mesh."""
        return int(self.triangles.shape[0])

    def move_point(self, index: int, new_x: float, new_y: float) -> PointMesh:
        """Return a new PointMesh with vertex ``index`` moved to ``(new_x, new_y)``."""
        if index < 0 or index >= len(self.point_set):
            raise IndexError(
                f"Point index {index} out of range for {len(self.point_set)} points."
            )
        if not (math.isfinite(new_x) and math.isfinite(new_y)):
            raise ValueError("new_x and new_y must be finite numbers.")

        new_coords = self.point_set.points.copy()
        new_coords[index, 0] = float(new_x)
        new_coords[index, 1] = float(new_y)
        updated_ps = PointSet(
            points=new_coords,
            point_ids=self.point_set.point_ids,
            coordinate_system=self.point_set.coordinate_system,
            attributes=self.point_set.attributes,
            metadata=self.point_set.metadata,
        )
        return PointMesh(
            point_set=updated_ps,
            triangles=self.triangles,
            face_colors=self.face_colors,
            point_colors=self.point_colors,
            image_size=self.image_size,
            metadata=self.metadata,
        )

    def warp_points(
        self,
        center_x: float,
        center_y: float,
        dx: float,
        dy: float,
        *,
        radius: float = 75.0,
    ) -> tuple[PointMesh, NDArray[np.int64]]:
        """Smoothly deform all points within ``radius`` using a cosine falloff.

        When ``radius <= 0``, moves only the single nearest point to ``(center_x, center_y)``.
        Returns the updated ``PointMesh`` and the 1D array of affected vertex indices.
        """
        if not all(math.isfinite(v) for v in (center_x, center_y, dx, dy, radius)):
            raise ValueError("center_x, center_y, dx, dy, and radius must be finite.")
        if len(self.point_set) == 0:
            return self, np.empty(0, dtype=np.int64)

        pts = self.point_set.points
        new_coords = pts.copy()
        dists = np.hypot(pts[:, 0] - float(center_x), pts[:, 1] - float(center_y))

        if radius <= 0.0:
            nearest = int(np.argmin(dists))
            new_coords[nearest, 0] += float(dx)
            new_coords[nearest, 1] += float(dy)
            affected = np.array([nearest], dtype=np.int64)
        else:
            mask = dists < float(radius)
            if not np.any(mask):
                nearest = int(np.argmin(dists))
                new_coords[nearest, 0] += float(dx)
                new_coords[nearest, 1] += float(dy)
                affected = np.array([nearest], dtype=np.int64)
            else:
                # Smooth cosine falloff: 1.0 at center -> 0.0 at radius boundary
                weights = 0.5 * (1.0 + np.cos(np.pi * (dists[mask] / float(radius))))
                new_coords[mask, 0] += float(dx) * weights
                new_coords[mask, 1] += float(dy) * weights
                affected = np.flatnonzero(mask).astype(np.int64)

        updated_ps = PointSet(
            points=new_coords,
            point_ids=self.point_set.point_ids,
            coordinate_system=self.point_set.coordinate_system,
            attributes=self.point_set.attributes,
            metadata=self.point_set.metadata,
        )
        updated_mesh = PointMesh(
            point_set=updated_ps,
            triangles=self.triangles,
            face_colors=self.face_colors,
            point_colors=self.point_colors,
            image_size=self.image_size,
            metadata=self.metadata,
        )
        return updated_mesh, affected


def rasterize_smooth_point_mesh(
    mesh: PointMesh,
    *,
    max_render_dim: int = 640,
) -> NDArray[np.uint8]:
    """Render smooth Gouraud (barycentric) per-vertex RGB interpolation for a PointMesh.

    Computes colors purely from ``mesh.point_set.points`` and ``mesh.point_colors``
    without accessing any source raster image, eliminating flat triangle facets.
    """
    if not isinstance(mesh, PointMesh):
        raise TypeError(f"Expected a PointMesh instance, got {type(mesh).__name__}.")
    if len(mesh.point_set) < 3:
        raise ValueError("PointMesh requires at least 3 points for smooth interpolation.")

    width, height = mesh.image_size
    longest = max(width, height)
    if longest > max_render_dim:
        scale = max_render_dim / float(longest)
        out_w = max(2, int(round(width * scale)))
        out_h = max(2, int(round(height * scale)))
    else:
        out_w, out_h = width, height

    pts = mesh.point_set.points
    colors = mesh.point_colors.astype(np.float32)
    tris = mesh.triangles

    sx = (out_w - 1.0) / max(float(width - 1), 1e-9)
    sy = (out_h - 1.0) / max(float(height - 1), 1e-9)
    out = np.zeros((out_h, out_w, 3), dtype=np.float32)

    # Direct barycentric rasterization over mesh.triangles (avoids rebuilding Qhull Delaunay).
    for i0, i1, i2 in tris:
        a, b, c = int(i0), int(i1), int(i2)
        x0, y0 = float(pts[a, 0]) * sx, float((height - 1.0) - pts[a, 1]) * sy
        x1, y1 = float(pts[b, 0]) * sx, float((height - 1.0) - pts[b, 1]) * sy
        x2, y2 = float(pts[c, 0]) * sx, float((height - 1.0) - pts[c, 1]) * sy

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) <= 1e-9:
            continue

        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(out_w - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(out_h - 1, int(math.ceil(max(y0, y1, y2))))
        if max_x < min_x or max_y < min_y:
            continue

        px = np.arange(min_x, max_x + 1, dtype=np.float64)[None, :]
        py = np.arange(min_y, max_y + 1, dtype=np.float64)[:, None]
        inv_denom = 1.0 / denom
        w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) * inv_denom
        w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) * inv_denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        c0, c1, c2 = colors[a], colors[b], colors[c]
        patch = (
            w0[inside, None] * c0
            + w1[inside, None] * c1
            + w2[inside, None] * c2
        )
        out[min_y : max_y + 1, min_x : max_x + 1][inside] = patch

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _prepare_rgb_image(
    image_or_path: str | Path | ArrayLike,
    max_dimension: int,
) -> NDArray[np.uint8]:
    """Load/validate an RGB uint8 image and resize proportionally if needed."""
    if isinstance(image_or_path, (str, Path)):
        rgb = load_sketch_image(image_or_path)
    else:
        arr = np.asarray(image_or_path)
        if arr.ndim == 2:
            rgb = np.stack((arr, arr, arr), axis=-1).astype(np.uint8, copy=False)
        elif arr.ndim == 3 and arr.shape[2] in (3, 4):
            rgb = arr[:, :, :3].astype(np.uint8, copy=False)
        else:
            raise ValueError(
                f"image must be 2D grayscale or 3D RGB/RGBA, got shape {arr.shape}."
            )

    if rgb.size == 0:
        raise ValueError("image must not be empty.")
    if isinstance(max_dimension, bool) or not isinstance(max_dimension, int) or max_dimension < 16:
        raise ValueError(f"max_dimension must be an integer >= 16, got {max_dimension!r}.")

    height, width = rgb.shape[:2]
    longest = max(height, width)
    if longest > max_dimension:
        scale = max_dimension / float(longest)
        new_w = max(2, int(round(width * scale)))
        new_h = max(2, int(round(height * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return rgb


def _normalize_importance_map(
    importance_map: ArrayLike | None,
    width: int,
    height: int,
) -> NDArray[np.float64] | None:
    """Validate and resize an optional (H, W) importance weight map."""
    if importance_map is None:
        return None
    arr = np.asarray(importance_map, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"importance_map must be a non-empty 2D array, got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("importance_map must contain only finite values.")
    if arr.shape != (height, width):
        arr = cv2.resize(arr, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.maximum(arr, 1e-3)


def _compute_detail_probability_map(
    rgb: NDArray[np.uint8],
    edge_weight: float,
    importance: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compute a perceptual CIELAB multi-channel detail probability map."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    grad_energy = np.zeros(rgb.shape[:2], dtype=np.float32)
    # Weight L* slightly higher than chromatic a*/b*, while preserving isoluminant color edges.
    for channel_idx, weight in ((0, 1.0), (1, 0.85), (2, 0.85)):
        ch = lab[:, :, channel_idx]
        gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3)
        grad_energy += weight * np.hypot(gx, gy)

    detail = np.sqrt(grad_energy + 1e-4)
    detail = cv2.GaussianBlur(detail, (5, 5), 0)

    detail_sum = float(np.sum(detail))
    if detail_sum > 0.0:
        detail_prob = detail.astype(np.float64) / detail_sum
    else:
        detail_prob = np.full(rgb.shape[:2], 1.0 / (rgb.shape[0] * rgb.shape[1]), dtype=np.float64)

    uniform_prob = np.full(rgb.shape[:2], 1.0 / (rgb.shape[0] * rgb.shape[1]), dtype=np.float64)
    combined = edge_weight * detail_prob + (1.0 - edge_weight) * uniform_prob
    if importance is not None:
        combined *= importance
    combined /= float(np.sum(combined))
    return combined


def _border_anchor_points(width: int, height: int, border_steps: int) -> NDArray[np.float64]:
    """Generate corner and border anchor points in image (x, y) coordinates."""
    steps = max(2, border_steps)
    xs = np.linspace(0.0, float(width - 1), steps)
    ys = np.linspace(0.0, float(height - 1), steps)

    top = np.column_stack((xs, np.zeros(steps)))
    bottom = np.column_stack((xs, np.full(steps, float(height - 1))))
    left = np.column_stack((np.zeros(steps - 2), ys[1:-1]))
    right = np.column_stack((np.full(steps - 2, float(width - 1)), ys[1:-1]))
    return np.vstack((top, bottom, left, right))


def _extract_edge_anchor_points(
    rgb: NDArray[np.uint8],
    max_edge_points: int,
) -> NDArray[np.float64]:
    """Extract contour vertices across CIELAB channels so color & luminance outlines stay sharp."""
    if max_edge_points <= 0:
        return np.empty((0, 2), dtype=np.float64)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    combined_edges = np.zeros(rgb.shape[:2], dtype=np.uint8)
    for ch_idx in (0, 1, 2):
        blurred = cv2.GaussianBlur(lab[:, :, ch_idx], (3, 3), 0)
        median_val = float(np.median(blurred))
        low = int(max(10, 0.66 * median_val))
        high = int(min(255, max(low + 20, 1.33 * median_val)))
        combined_edges = cv2.bitwise_or(combined_edges, cv2.Canny(blurred, low, high))

    contours, _ = cv2.findContours(combined_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.empty((0, 2), dtype=np.float64)

    collected: list[np.ndarray] = []
    for contour in contours:
        if contour.shape[0] < 2:
            continue
        approx = cv2.approxPolyDP(contour, epsilon=1.5, closed=False)
        pts = approx.reshape(-1, 2).astype(np.float64)
        collected.append(pts)

    if not collected:
        return np.empty((0, 2), dtype=np.float64)

    all_edge_pts = np.vstack(collected)
    if len(all_edge_pts) > max_edge_points:
        step = len(all_edge_pts) / float(max_edge_points)
        indices = np.floor(np.arange(max_edge_points) * step).astype(np.int64)
        all_edge_pts = all_edge_pts[indices]

    return all_edge_pts


def sample_detail_points_from_image(
    rgb: NDArray[np.uint8],
    *,
    point_count: int = 3000,
    edge_weight: float = 0.78,
    border_anchors_per_side: int = 12,
    importance_map: ArrayLike | None = None,
    seed: int | None = 42,
) -> PointSet:
    """Sample detail-preserving 2D points from an RGB image in ``cartesian_2d`` (+Y up).

    Combines border anchors, Canny edge-aligned contour vertices (for sharp outlines),
    and Sobel-weighted interior fill points.
    """
    if isinstance(point_count, bool) or not isinstance(point_count, int) or point_count < 10:
        raise ValueError(f"point_count must be an integer >= 10, got {point_count!r}.")
    if (
        isinstance(edge_weight, bool)
        or not isinstance(edge_weight, (int, float))
        or not (0.0 <= edge_weight <= 1.0)
    ):
        raise ValueError(f"edge_weight must be in [0.0, 1.0], got {edge_weight!r}.")

    height, width = rgb.shape[:2]
    anchors = _border_anchor_points(width, height, border_anchors_per_side)

    remaining_budget = max(0, point_count - len(anchors))
    edge_budget = int(remaining_budget * 0.45 * float(edge_weight))
    edge_pts = _extract_edge_anchor_points(rgb, edge_budget)

    # Deduplicate edge points that fall on the exact same pixel as anchors or each other
    if len(edge_pts) > 0:
        rounded = np.round(edge_pts).astype(np.int64)
        _, unique_idx = np.unique(rounded, axis=0, return_index=True)
        edge_pts = edge_pts[np.sort(unique_idx)]
        edge_pts[:, 0] = np.clip(edge_pts[:, 0], 0.5, width - 1.5)
        edge_pts[:, 1] = np.clip(edge_pts[:, 1], 0.5, height - 1.5)

    interior_count = max(
        0,
        min(point_count - len(anchors) - len(edge_pts), (width * height) - 1),
    )

    chunks = [anchors]
    if len(edge_pts) > 0:
        chunks.append(edge_pts)

    if interior_count > 0:
        norm_imp = _normalize_importance_map(importance_map, width, height)
        prob_map = _compute_detail_probability_map(rgb, float(edge_weight), norm_imp)
        rng = np.random.default_rng(seed)
        flat_indices = rng.choice(
            prob_map.size,
            size=interior_count,
            replace=False,
            p=prob_map.ravel(),
        )
        ys_img, xs_img = np.divmod(flat_indices, width)
        jitter_x = rng.uniform(-0.35, 0.35, size=interior_count)
        jitter_y = rng.uniform(-0.35, 0.35, size=interior_count)
        interior_xy = np.column_stack(
            (
                np.clip(xs_img.astype(np.float64) + jitter_x, 0.5, width - 1.5),
                np.clip(ys_img.astype(np.float64) + jitter_y, 0.5, height - 1.5),
            )
        )
        chunks.append(interior_xy)

    img_coords = np.vstack(chunks)

    # Explicit image (+Y down) -> cartesian_2d (+Y up) conversion
    cart_coords = img_coords.copy()
    cart_coords[:, 1] = (height - 1.0) - img_coords[:, 1]

    return PointSet(
        points=cart_coords,
        coordinate_system=DEFAULT_COORDINATE_SYSTEM,
        metadata={
            "method": "image_detail_sampling",
            "image_size": [int(width), int(height)],
            "point_count": len(cart_coords),
            "edge_points": len(edge_pts),
            "edge_weight": float(edge_weight),
            "seed": seed,
        },
    )


def _triangulate_valid_simplices(pts: NDArray[np.float64]) -> NDArray[np.int64]:
    """Run Delaunay triangulation and filter degenerate zero-area triangles."""
    delaunay = Delaunay(pts)
    simplices = delaunay.simplices.astype(np.int64)
    p0 = pts[simplices[:, 0]]
    p1 = pts[simplices[:, 1]]
    p2 = pts[simplices[:, 2]]
    areas = 0.5 * np.abs(
        (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
        - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    )
    return simplices[areas > 1e-9]


def _sample_triangle_rgb_and_variance(
    pts: NDArray[np.float64],
    simplices: NDArray[np.int64],
    rgb: NDArray[np.uint8],
) -> tuple[NDArray[np.uint8], NDArray[np.float64]]:
    """Sample 7 barycentric points per triangle to get accurate RGB and color variance."""
    height, width = rgb.shape[:2]
    v0 = pts[simplices[:, 0]]
    v1 = pts[simplices[:, 1]]
    v2 = pts[simplices[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0

    sample_groups = [
        centroids,
        0.5 * (centroids + v0),
        0.5 * (centroids + v1),
        0.5 * (centroids + v2),
        0.5 * (v0 + v1),
        0.5 * (v1 + v2),
        0.5 * (v2 + v0),
    ]

    all_samples = np.empty((len(sample_groups), simplices.shape[0], 3), dtype=np.float64)
    for g_idx, sample_pts in enumerate(sample_groups):
        sx = np.clip(np.round(sample_pts[:, 0]).astype(np.int64), 0, width - 1)
        sy = np.clip(np.round((height - 1.0) - sample_pts[:, 1]).astype(np.int64), 0, height - 1)
        all_samples[g_idx] = rgb[sy, sx].astype(np.float64)

    mean_rgb = np.clip(np.round(np.mean(all_samples, axis=0)), 0, 255).astype(np.uint8)
    color_var = np.sum(np.var(all_samples, axis=0), axis=1)
    return mean_rgb, color_var


def _adaptive_refine_points(
    initial_points: NDArray[np.float64],
    rgb: NDArray[np.uint8],
    *,
    extra_budget: int,
    refinement_passes: int,
    importance: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Insert additional points inside the highest-error triangles to sharpen fine details."""
    pts = initial_points
    if extra_budget <= 0 or refinement_passes <= 0 or len(pts) < 4:
        return pts

    height, width = rgb.shape[:2]
    per_pass_budget = max(1, extra_budget // refinement_passes)
    remaining = extra_budget

    for _ in range(refinement_passes):
        if remaining <= 0:
            break
        simplices = _triangulate_valid_simplices(pts)
        if simplices.shape[0] == 0:
            break

        _, color_var = _sample_triangle_rgb_and_variance(pts, simplices, rgb)
        p0, p1, p2 = pts[simplices[:, 0]], pts[simplices[:, 1]], pts[simplices[:, 2]]
        areas = 0.5 * np.abs(
            (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
            - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
        )
        # Prioritize triangles with both large area and high internal color variance.
        scores = color_var * np.sqrt(areas + 1e-6)
        if importance is not None:
            centroids = (p0 + p1 + p2) / 3.0
            cx = np.clip(np.round(centroids[:, 0]).astype(np.int64), 0, width - 1)
            cy = np.clip(np.round((height - 1.0) - centroids[:, 1]).astype(np.int64), 0, height - 1)
            scores *= importance[cy, cx]
        take = min(per_pass_budget, remaining, int(np.sum(scores > 1.0)))
        if take <= 0:
            break

        top_indices = np.argpartition(scores, -take)[-take:]
        new_centroids = (p0[top_indices] + p1[top_indices] + p2[top_indices]) / 3.0

        # Avoid adding points virtually identical to existing ones
        existing_rounded = {
            (int(round(x)), int(round(y))) for x, y in pts
        }
        filtered: list[tuple[float, float]] = []
        for cx, cy in new_centroids:
            key = (int(round(float(cx))), int(round(float(cy))))
            if key not in existing_rounded:
                existing_rounded.add(key)
                filtered.append((float(cx), float(cy)))

        if not filtered:
            break

        pts = np.vstack((pts, np.asarray(filtered, dtype=np.float64)))
        remaining -= len(filtered)

    return pts


def image_to_point_mesh(
    image_or_path: str | Path | ArrayLike,
    *,
    point_count: int = 3000,
    edge_weight: float = 0.78,
    max_dimension: int = 800,
    refinement_passes: int = 2,
    importance_map: ArrayLike | None = None,
    seed: int | None = 42,
) -> PointMesh:
    """Reconstruct a 2D image as a colored Delaunay PointMesh anchored to detail points.

    Args:
        image_or_path: Path to an image file or a 2D/3D NumPy image array.
        point_count: Target number of sample points (more points = finer detail).
        edge_weight: Balance in ``[0, 1]`` between edge/detail density and uniform fill.
        max_dimension: Resize proportionally if longest image side exceeds this value.
        refinement_passes: Adaptive error-guided subdivision passes (>= 0).
        seed: Optional random seed for reproducible sampling.

    Returns:
        A ``PointMesh`` whose vertices, Delaunay triangles, and sampled RGB colors
        reconstruct the input image and support interactive point movement.
    """
    if (
        isinstance(refinement_passes, bool)
        or not isinstance(refinement_passes, int)
        or refinement_passes < 0
    ):
        raise ValueError(
            f"refinement_passes must be a non-negative integer, got {refinement_passes!r}."
        )

    rgb = _prepare_rgb_image(image_or_path, max_dimension=max_dimension)
    height, width = rgb.shape[:2]
    norm_imp = _normalize_importance_map(importance_map, width, height)

    if refinement_passes > 0 and point_count >= 100:
        initial_count = max(10, int(round(point_count * 0.75)))
        extra_budget = point_count - initial_count
    else:
        initial_count = point_count
        extra_budget = 0

    initial_ps = sample_detail_points_from_image(
        rgb,
        point_count=initial_count,
        edge_weight=edge_weight,
        importance_map=norm_imp,
        seed=seed,
    )

    refined_coords = _adaptive_refine_points(
        initial_ps.points,
        rgb,
        extra_budget=extra_budget,
        refinement_passes=refinement_passes,
        importance=norm_imp,
    )
    point_set = PointSet(
        points=refined_coords,
        coordinate_system=DEFAULT_COORDINATE_SYSTEM,
        metadata={
            **initial_ps.metadata,
            "point_count": len(refined_coords),
            "refinement_passes": refinement_passes,
        },
    )

    pts = point_set.points
    valid_simplices = _triangulate_valid_simplices(pts)
    face_colors, _ = _sample_triangle_rgb_and_variance(pts, valid_simplices, rgb)

    # Sample per-vertex RGB colors
    vx = np.clip(np.round(pts[:, 0]).astype(np.int64), 0, width - 1)
    vy = np.clip(np.round((height - 1.0) - pts[:, 1]).astype(np.int64), 0, height - 1)
    point_colors = rgb[vy, vx].astype(np.uint8, copy=True)

    return PointMesh(
        point_set=point_set,
        triangles=valid_simplices,
        face_colors=face_colors,
        point_colors=point_colors,
        image_size=(int(width), int(height)),
        metadata={
            "method": "delaunay_point_mesh",
            "point_count": len(point_set),
            "triangle_count": int(valid_simplices.shape[0]),
            "edge_weight": float(edge_weight),
            "refinement_passes": refinement_passes,
            "seed": seed,
        },
    )
