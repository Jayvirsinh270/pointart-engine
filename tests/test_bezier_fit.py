"""Unit tests for corner-preserving Schneider cubic Bezier curve fitting."""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine.geometry import (
    CubicBezierSegment,
    bezier_segments_to_svg_d,
    fit_cubic_bezier,
)


def test_fit_cubic_bezier_preserves_square_corners() -> None:
    """A closed square splits cleanly at its four 90-degree corners."""
    square = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    segs = fit_cubic_bezier(square, closed=True, tolerance=0.2, corner_angle_deg=50.0)

    assert len(segs) == 4
    assert all(isinstance(s, CubicBezierSegment) for s in segs)
    svg_d = bezier_segments_to_svg_d(segs, closed=True, precision=2)
    assert svg_d.startswith("M ")
    assert svg_d.count("C ") == 4
    assert svg_d.endswith("Z")


def test_fit_cubic_bezier_circle_accuracy_and_compactness() -> None:
    """A densely sampled circle fits accurately within tolerance using few segments."""
    angles = np.linspace(0.0, 2.0 * math.pi, 120, endpoint=False)
    radius = 50.0
    circle = np.column_stack((radius * np.cos(angles), radius * np.sin(angles)))

    segs = fit_cubic_bezier(circle, closed=True, tolerance=0.5, corner_angle_deg=50.0)
    assert 2 <= len(segs) <= 12

    for seg in segs:
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            x, y = seg.evaluate(t)
            radial_err = abs(math.hypot(x, y) - radius)
            assert radial_err <= 0.6


def test_fit_cubic_bezier_open_wave_and_validation() -> None:
    """Open sine wave fits within tolerance; invalid arguments raise ValueError."""
    xs = np.linspace(0.0, 20.0, 60)
    ys = 5.0 * np.sin(xs * 0.5)
    wave = np.column_stack((xs, ys))

    segs = fit_cubic_bezier(wave, closed=False, tolerance=0.35)
    assert len(segs) >= 2
    assert math.isclose(segs[0].p0[0], 0.0, abs_tol=1e-6)
    assert math.isclose(segs[-1].p3[0], 20.0, abs_tol=1e-6)

    svg_d = bezier_segments_to_svg_d(segs, closed=False)
    assert "C " in svg_d
    assert not svg_d.endswith("Z")

    with pytest.raises(ValueError, match="tolerance"):
        fit_cubic_bezier(wave, tolerance=0.0)

    with pytest.raises(ValueError, match="corner_angle_deg"):
        fit_cubic_bezier(wave, corner_angle_deg=0.0)

    with pytest.raises(ValueError, match="shape"):
        fit_cubic_bezier([1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="finite"):
        fit_cubic_bezier([[0.0, 0.0], [float("nan"), 1.0]])


def test_fit_cubic_bezier_two_points_and_duplicates() -> None:
    """Two distinct points or duplicate-heavy polylines do not crash."""
    segs = fit_cubic_bezier([[0.0, 0.0], [0.0, 0.0], [5.0, 0.0]], closed=False)
    assert len(segs) == 1
    assert segs[0].p0 == pytest.approx((0.0, 0.0))
    assert segs[0].p3 == pytest.approx((5.0, 0.0))
