"""Path ordering optimization: inside-out laser cuts and reversible plotter TSP sort."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from engine.data.shape import Shape
from engine.geometry.centerline import CenterlineStroke


@dataclass(frozen=True)
class PathOrderResult:
    """Optimized stroke sequence paired with pen-up / laser-off travel telemetry."""

    strokes: list[CenterlineStroke]
    raw_travel: float
    optimized_travel: float

    @property
    def reduction_pct(self) -> float:
        if self.raw_travel <= 1e-9:
            return 0.0
        return max(0.0, (1.0 - self.optimized_travel / self.raw_travel) * 100.0)


def order_cut_shapes_inside_out(shapes: Sequence[Shape]) -> list[Shape]:
    """Order closed CUT shapes so enclosed inner parts cut strictly before outer shells.

    If the outer perimeter drops out first on a laser bed or CNC router, inner cutouts
    lose registration. Sorting by nesting depth descending (then smallest area first)
    guarantees safe inside-out machining.
    """
    shape_list = list(shapes)
    n = len(shape_list)
    if n <= 1:
        return shape_list

    depths = [0] * n
    areas = [s.area for s in shape_list]
    for i in range(n):
        poly_i = shape_list[i].geometry
        rep_i = poly_i.representative_point()
        for j in range(n):
            if i == j or areas[j] <= areas[i]:
                continue
            if shape_list[j].geometry.contains(rep_i):
                depths[i] += 1

    indices = list(range(n))
    indices.sort(key=lambda idx: (-depths[idx], areas[idx]))
    return [shape_list[idx] for idx in indices]


def _travel_distance(strokes: Sequence[CenterlineStroke]) -> float:
    if len(strokes) < 2:
        return 0.0
    total = 0.0
    for prev, curr in zip(strokes[:-1], strokes[1:]):
        end_p = prev.points[0] if prev.closed else prev.points[-1]
        start_c = curr.points[0]
        total += math.hypot(float(start_c[0] - end_p[0]), float(start_c[1] - end_p[1]))
    return total


def _reverse_stroke(stroke: CenterlineStroke) -> CenterlineStroke:
    return CenterlineStroke(
        stroke_id=stroke.stroke_id,
        points=stroke.points[::-1].copy(),
        closed=stroke.closed,
        layer=stroke.layer,
        metadata=stroke.metadata,
    )


def optimize_score_stroke_order(
    strokes: Sequence[CenterlineStroke],
    *,
    two_opt_passes: int = 1,
) -> PathOrderResult:
    """Reorder and optionally reverse open strokes to minimize rapid pen-up travel.

    Uses a greedy Nearest-Neighbor pass allowing open-path reversal (``start <-> end``)
    followed by bounded 2-opt local refinement on modest stroke counts.
    """
    stroke_list = list(strokes)
    raw_travel = _travel_distance(stroke_list)
    n = len(stroke_list)
    if n <= 1:
        return PathOrderResult(
            strokes=stroke_list,
            raw_travel=raw_travel,
            optimized_travel=raw_travel,
        )

    starts = np.asarray([s.points[0] for s in stroke_list], dtype=np.float64)
    ends = np.asarray([s.points[0] if s.closed else s.points[-1] for s in stroke_list], dtype=np.float64)

    remaining = np.ones(n, dtype=bool)
    ordered_idx: list[int] = [0]
    reversed_flags: list[bool] = [False]
    remaining[0] = False
    curr_x, curr_y = float(ends[0, 0]), float(ends[0, 1])

    for _ in range(n - 1):
        cand = np.flatnonzero(remaining)
        d_start = np.hypot(starts[cand, 0] - curr_x, starts[cand, 1] - curr_y)
        d_end = np.hypot(ends[cand, 0] - curr_x, ends[cand, 1] - curr_y)
        best_s = int(np.argmin(d_start))
        best_e = int(np.argmin(d_end))

        # Only reverse open strokes
        if d_end[best_e] < d_start[best_s] and not stroke_list[int(cand[best_e])].closed:
            pick = int(cand[best_e])
            ordered_idx.append(pick)
            reversed_flags.append(True)
            curr_x, curr_y = float(starts[pick, 0]), float(starts[pick, 1])
        else:
            pick = int(cand[best_s])
            ordered_idx.append(pick)
            reversed_flags.append(False)
            curr_x, curr_y = float(ends[pick, 0]), float(ends[pick, 1])
        remaining[pick] = False

    ordered = [
        _reverse_stroke(stroke_list[idx]) if rev else stroke_list[idx]
        for idx, rev in zip(ordered_idx, reversed_flags)
    ]

    # Fast bounded 2-opt refinement for moderate stroke counts (<= 250)
    if two_opt_passes > 0 and 4 <= n <= 250:
        for _ in range(two_opt_passes):
            improved = False
            for i in range(1, n - 2):
                prev_end = ordered[i - 1].points[0] if ordered[i - 1].closed else ordered[i - 1].points[-1]
                for j in range(i + 1, n - 1):
                    seg_i_start = ordered[i].points[0]
                    seg_j_end = ordered[j].points[0] if ordered[j].closed else ordered[j].points[-1]
                    next_start = ordered[j + 1].points[0]
                    cur_cost = math.hypot(
                        float(seg_i_start[0] - prev_end[0]), float(seg_i_start[1] - prev_end[1])
                    ) + math.hypot(
                        float(next_start[0] - seg_j_end[0]), float(next_start[1] - seg_j_end[1])
                    )
                    new_cost = math.hypot(
                        float(seg_j_end[0] - prev_end[0]), float(seg_j_end[1] - prev_end[1])
                    ) + math.hypot(
                        float(next_start[0] - seg_i_start[0]), float(next_start[1] - seg_i_start[1])
                    )
                    if new_cost + 1e-6 < cur_cost:
                        segment = [
                            _reverse_stroke(s) if not s.closed else s
                            for s in reversed(ordered[i : j + 1])
                        ]
                        ordered[i : j + 1] = segment
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                break

    opt_travel = _travel_distance(ordered)
    return PathOrderResult(
        strokes=ordered,
        raw_travel=raw_travel,
        optimized_travel=opt_travel,
    )
