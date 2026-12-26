"""Unit tests for inside-out laser cut ordering and reversible plotter TSP sort."""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from engine.data import Shape
from engine.geometry import (
    CenterlineStroke,
    optimize_score_stroke_order,
    order_cut_shapes_inside_out,
)


def test_order_cut_shapes_inside_out() -> None:
    """Enclosed inner shapes always sort strictly before their enclosing outer shell."""
    outer = Shape(
        geometry=Polygon([(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]),
        shape_id="outer",
    )
    mid = Shape(
        geometry=Polygon([(20.0, 20.0), (80.0, 20.0), (80.0, 80.0), (20.0, 80.0)]),
        shape_id="mid",
    )
    inner = Shape(
        geometry=Polygon([(40.0, 40.0), (60.0, 40.0), (60.0, 60.0), (40.0, 60.0)]),
        shape_id="inner",
    )
    ordered = order_cut_shapes_inside_out([outer, mid, inner])
    assert [s.shape_id for s in ordered] == ["inner", "mid", "outer"]


def test_optimize_score_stroke_order_reduces_travel() -> None:
    """Nearest-neighbor ordering with stroke reversal strongly reduces pen-up travel."""
    strokes = [
        CenterlineStroke("s0", np.array([[0.0, 0.0], [10.0, 0.0]])),
        CenterlineStroke("s1", np.array([[100.0, 0.0], [110.0, 0.0]])),
        CenterlineStroke("s2", np.array([[20.0, 0.0], [12.0, 0.0]])),  # reversed near s0!
        CenterlineStroke("s3", np.array([[90.0, 0.0], [98.0, 0.0]])),
        CenterlineStroke("s4", np.array([[25.0, 0.0], [35.0, 0.0]])),
    ]
    res = optimize_score_stroke_order(strokes)
    assert res.optimized_travel < res.raw_travel
    assert res.reduction_pct > 50.0
    assert len(res.strokes) == 5
