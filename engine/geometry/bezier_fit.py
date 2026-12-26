"""Corner-preserving cubic Bezier curve fitting (Philip J. Schneider, Graphics Gems)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

_EPS = 1e-12
_MAX_RECURSION_DEPTH = 16
_MAX_NEWTON_ITERS = 4


@dataclass(frozen=True)
class CubicBezierSegment:
    """Single 2D cubic Bezier curve defined by anchor and control points."""

    p0: tuple[float, float]
    c1: tuple[float, float]
    c2: tuple[float, float]
    p3: tuple[float, float]

    def evaluate(self, t: float) -> tuple[float, float]:
        """Evaluate the curve at parameter ``t`` in ``[0, 1]``."""
        mt = 1.0 - t
        b0 = mt * mt * mt
        b1 = 3.0 * mt * mt * t
        b2 = 3.0 * mt * t * t
        b3 = t * t * t
        x = b0 * self.p0[0] + b1 * self.c1[0] + b2 * self.c2[0] + b3 * self.p3[0]
        y = b0 * self.p0[1] + b1 * self.c1[1] + b2 * self.c2[1] + b3 * self.p3[1]
        return (float(x), float(y))


def _normalize(vec: NDArray[np.float64]) -> NDArray[np.float64]:
    length = float(np.hypot(vec[0], vec[1]))
    if length <= _EPS:
        return np.array([0.0, 0.0], dtype=np.float64)
    return vec / length


def _deduplicate_points(
    pts: NDArray[np.float64],
    *,
    closed: bool,
    tol: float = 1e-9,
) -> NDArray[np.float64]:
    if len(pts) == 0:
        return pts
    kept = [pts[0]]
    for pt in pts[1:]:
        if math.hypot(float(pt[0] - kept[-1][0]), float(pt[1] - kept[-1][1])) > tol:
            kept.append(pt)
    if closed and len(kept) > 1:
        if math.hypot(float(kept[0][0] - kept[-1][0]), float(kept[0][1] - kept[-1][1])) <= tol:
            kept.pop()
    return np.asarray(kept, dtype=np.float64)


def _eval_bezier_array(
    p0: NDArray[np.float64],
    c1: NDArray[np.float64],
    c2: NDArray[np.float64],
    p3: NDArray[np.float64],
    u: NDArray[np.float64],
) -> NDArray[np.float64]:
    mt = 1.0 - u
    return (
        (mt**3)[:, None] * p0
        + (3.0 * (mt**2) * u)[:, None] * c1
        + (3.0 * mt * (u**2))[:, None] * c2
        + (u**3)[:, None] * p3
    )


def _chord_length_parameterize(pts: NDArray[np.float64]) -> NDArray[np.float64]:
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total = float(cum[-1])
    if total <= _EPS:
        return np.linspace(0.0, 1.0, len(pts), dtype=np.float64)
    return cum / total


def _generate_bezier(
    pts: NDArray[np.float64],
    u: NDArray[np.float64],
    t_hat_1: NDArray[np.float64],
    t_hat_2: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    p0 = pts[0]
    p3 = pts[-1]
    mt = 1.0 - u
    b0 = mt**3
    b1 = 3.0 * (mt**2) * u
    b2 = 3.0 * mt * (u**2)
    b3 = u**3

    a1 = b1[:, None] * t_hat_1[None, :]
    a2 = b2[:, None] * t_hat_2[None, :]

    c00 = float(np.sum(a1 * a1))
    c01 = float(np.sum(a1 * a2))
    c11 = float(np.sum(a2 * a2))

    tmp = pts - ((b0 + b1)[:, None] * p0 + (b2 + b3)[:, None] * p3)
    x0 = float(np.sum(a1 * tmp))
    x1 = float(np.sum(a2 * tmp))

    det_c0_c1 = c00 * c11 - c01 * c01
    det_c0_x = c00 * x1 - c01 * x0
    det_x_c1 = x0 * c11 - c01 * x1

    if abs(det_c0_c1) > _EPS:
        alpha_l = det_x_c1 / det_c0_c1
        alpha_r = det_c0_x / det_c0_c1
    else:
        alpha_l = 0.0
        alpha_r = 0.0

    seg_len = float(np.hypot(p3[0] - p0[0], p3[1] - p0[1]))
    epsilon = 1e-6 * max(seg_len, 1.0)
    max_alpha = max(seg_len * 2.0, epsilon * 10.0)
    if (
        not (math.isfinite(alpha_l) and math.isfinite(alpha_r))
        or alpha_l < epsilon
        or alpha_r < epsilon
        or alpha_l > max_alpha
        or alpha_r > max_alpha
    ):
        dist = seg_len / 3.0
        c1 = p0 + t_hat_1 * dist
        c2 = p3 + t_hat_2 * dist
        return p0, c1, c2, p3

    return p0, p0 + t_hat_1 * alpha_l, p3 + t_hat_2 * alpha_r, p3


def _newton_raphson_reparameterize(
    pts: NDArray[np.float64],
    u: NDArray[np.float64],
    p0: NDArray[np.float64],
    c1: NDArray[np.float64],
    c2: NDArray[np.float64],
    p3: NDArray[np.float64],
) -> NDArray[np.float64]:
    mt = 1.0 - u
    q = _eval_bezier_array(p0, c1, c2, p3, u)
    # First derivative Q'(u)
    qp = (
        3.0 * (mt**2)[:, None] * (c1 - p0)
        + 6.0 * (mt * u)[:, None] * (c2 - c1)
        + 3.0 * (u**2)[:, None] * (p3 - c2)
    )
    # Second derivative Q''(u)
    qpp = 6.0 * mt[:, None] * (c2 - 2.0 * c1 + p0) + 6.0 * u[:, None] * (p3 - 2.0 * c2 + c1)

    diff = q - pts
    num = np.sum(diff * qp, axis=1)
    den = np.sum(qp * qp, axis=1) + np.sum(diff * qpp, axis=1)

    u_new = u.copy()
    valid = np.abs(den) > _EPS
    u_new[valid] = u[valid] - num[valid] / den[valid]
    u_new = np.clip(u_new, 0.0, 1.0)
    u_new[0] = 0.0
    u_new[-1] = 1.0
    return u_new


def _compute_max_error(
    pts: NDArray[np.float64],
    u: NDArray[np.float64],
    p0: NDArray[np.float64],
    c1: NDArray[np.float64],
    c2: NDArray[np.float64],
    p3: NDArray[np.float64],
) -> tuple[float, int]:
    fitted = _eval_bezier_array(p0, c1, c2, p3, u)
    deltas = fitted - pts
    sq_dists = deltas[:, 0] ** 2 + deltas[:, 1] ** 2
    # Split only at an interior point when possible
    if len(pts) > 2:
        sq_dists[0] = -1.0
        sq_dists[-1] = -1.0
        split_idx = int(np.argmax(sq_dists))
        max_sq = float(sq_dists[split_idx])
    else:
        split_idx = 1
        max_sq = float(np.max(sq_dists))
    return max(0.0, max_sq), split_idx


def _make_segment(
    p0: NDArray[np.float64],
    c1: NDArray[np.float64],
    c2: NDArray[np.float64],
    p3: NDArray[np.float64],
) -> CubicBezierSegment:
    return CubicBezierSegment(
        p0=(float(p0[0]), float(p0[1])),
        c1=(float(c1[0]), float(c1[1])),
        c2=(float(c2[0]), float(c2[1])),
        p3=(float(p3[0]), float(p3[1])),
    )


def _fit_cubic_span(
    pts: NDArray[np.float64],
    t_hat_1: NDArray[np.float64],
    t_hat_2: NDArray[np.float64],
    error_sq: float,
    depth: int,
) -> list[CubicBezierSegment]:
    n = len(pts)
    if n < 2:
        return []
    if n == 2:
        p0, p3 = pts[0], pts[1]
        dist = float(np.hypot(p3[0] - p0[0], p3[1] - p0[1])) / 3.0
        return [_make_segment(p0, p0 + t_hat_1 * dist, p3 + t_hat_2 * dist, p3)]

    u = _chord_length_parameterize(pts)
    p0, c1, c2, p3 = _generate_bezier(pts, u, t_hat_1, t_hat_2)
    max_err_sq, split_idx = _compute_max_error(pts, u, p0, c1, c2, p3)
    if max_err_sq <= error_sq:
        return [_make_segment(p0, c1, c2, p3)]

    iter_error_sq = max(error_sq * 4.0, error_sq + 1e-6)
    if max_err_sq < iter_error_sq:
        u_prime = u
        for _ in range(_MAX_NEWTON_ITERS):
            u_prime = _newton_raphson_reparameterize(pts, u_prime, p0, c1, c2, p3)
            p0, c1, c2, p3 = _generate_bezier(pts, u_prime, t_hat_1, t_hat_2)
            max_err_sq, split_idx = _compute_max_error(pts, u_prime, p0, c1, c2, p3)
            if max_err_sq <= error_sq:
                return [_make_segment(p0, c1, c2, p3)]

    if depth >= _MAX_RECURSION_DEPTH or split_idx <= 0 or split_idx >= n - 1:
        return [_make_segment(p0, c1, c2, p3)]

    t_center = _normalize(pts[split_idx - 1] - pts[split_idx + 1])
    if float(np.hypot(t_center[0], t_center[1])) <= _EPS:
        t_center = _normalize(pts[split_idx] - pts[split_idx + 1])

    left = _fit_cubic_span(pts[: split_idx + 1], t_hat_1, t_center, error_sq, depth + 1)
    right = _fit_cubic_span(pts[split_idx:], -t_center, t_hat_2, error_sq, depth + 1)
    return left + right


def _find_corner_indices(
    pts: NDArray[np.float64],
    *,
    closed: bool,
    corner_angle_deg: float,
) -> list[int]:
    n = len(pts)
    if n < 3 or corner_angle_deg >= 180.0:
        return []
    cos_threshold = math.cos(math.radians(corner_angle_deg))
    corners: list[int] = []

    indices = range(n) if closed else range(1, n - 1)
    for i in indices:
        prev_pt = pts[(i - 1) % n]
        curr_pt = pts[i]
        next_pt = pts[(i + 1) % n]
        v1 = _normalize(curr_pt - prev_pt)
        v2 = _normalize(next_pt - curr_pt)
        dot = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
        if dot <= cos_threshold:
            corners.append(i)
    return corners


def fit_cubic_bezier(
    points: ArrayLike,
    *,
    closed: bool = False,
    tolerance: float = 1.0,
    corner_angle_deg: float = 50.0,
) -> list[CubicBezierSegment]:
    """Fit corner-preserving cubic Bezier curves to an ordered 2D polyline.

    Args:
        points: Ordered ``(N, 2)`` sequence of 2D coordinates.
        closed: True for closed polygon rings; False for open strokes.
        tolerance: Maximum allowed fitting error in the input coordinate units (> 0).
        corner_angle_deg: Turning angle threshold (in degrees) above which vertices
            are preserved as sharp corners (e.g. ``50.0``).

    Returns:
        Ordered list of ``CubicBezierSegment`` objects covering the input polyline.
    """
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not math.isfinite(tolerance)
        or tolerance <= 0.0
    ):
        raise ValueError(f"tolerance must be a positive finite number, got {tolerance!r}.")
    if (
        isinstance(corner_angle_deg, bool)
        or not isinstance(corner_angle_deg, (int, float))
        or not math.isfinite(corner_angle_deg)
        or not (0.0 < corner_angle_deg <= 180.0)
    ):
        raise ValueError(
            f"corner_angle_deg must be in (0, 180], got {corner_angle_deg!r}."
        )

    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), got {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("points must contain only finite coordinates.")

    pts = _deduplicate_points(arr, closed=closed)
    n = len(pts)
    if n < 2:
        return []
    if n == 2:
        p0, p3 = pts[0], pts[1]
        d = (p3 - p0) / 3.0
        segs = [_make_segment(p0, p0 + d, p3 - d, p3)]
        if closed:
            segs.append(_make_segment(p3, p3 - d, p0 + d, p0))
        return segs

    error_sq = float(tolerance) * float(tolerance)
    corners = _find_corner_indices(pts, closed=closed, corner_angle_deg=corner_angle_deg)

    spans: list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]] = []
    if closed:
        if corners:
            # Rotate closed loop so it begins/ends cleanly at a sharp corner
            shifted_corners = corners
            for idx, start_i in enumerate(shifted_corners):
                end_i = shifted_corners[(idx + 1) % len(shifted_corners)]
                if end_i > start_i:
                    span_pts = pts[start_i : end_i + 1]
                else:
                    span_pts = np.vstack((pts[start_i:], pts[: end_i + 1]))
                t1 = _normalize(span_pts[1] - span_pts[0])
                t2 = _normalize(span_pts[-2] - span_pts[-1])
                spans.append((span_pts, t1, t2))
        else:
            # Smooth closed loop: share tangent across seam vertex 0
            span_pts = np.vstack((pts, pts[0:1]))
            shared_tangent = _normalize(pts[1] - pts[-1])
            if float(np.hypot(shared_tangent[0], shared_tangent[1])) <= _EPS:
                shared_tangent = _normalize(pts[1] - pts[0])
            spans.append((span_pts, shared_tangent, -shared_tangent))
    else:
        split_indices = [0] + corners + [n - 1]
        for start_i, end_i in zip(split_indices[:-1], split_indices[1:]):
            span_pts = pts[start_i : end_i + 1]
            t1 = _normalize(span_pts[1] - span_pts[0])
            t2 = _normalize(span_pts[-2] - span_pts[-1])
            spans.append((span_pts, t1, t2))

    segments: list[CubicBezierSegment] = []
    for span_pts, t1, t2 in spans:
        segments.extend(_fit_cubic_span(span_pts, t1, t2, error_sq, depth=0))
    return segments


def bezier_segments_to_svg_d(
    segments: Sequence[CubicBezierSegment],
    *,
    closed: bool = False,
    precision: int = 3,
) -> str:
    """Serialize cubic Bezier segments into an SVG path ``d`` string."""
    if not segments:
        return ""
    first = segments[0]
    parts = [f"M {first.p0[0]:.{precision}f} {first.p0[1]:.{precision}f}"]
    for seg in segments:
        parts.append(
            f"C {seg.c1[0]:.{precision}f} {seg.c1[1]:.{precision}f}, "
            f"{seg.c2[0]:.{precision}f} {seg.c2[1]:.{precision}f}, "
            f"{seg.p3[0]:.{precision}f} {seg.p3[1]:.{precision}f}"
        )
    if closed:
        parts.append("Z")
    return " ".join(parts)
