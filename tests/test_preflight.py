"""Unit tests for Milestone 3 fabrication preflight checks."""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from engine.data import Shape
from engine.geometry import (
    CenterlineStroke,
    deduplicate_polylines,
    detect_duplicate_segments,
    run_preflight_check,
)


def test_detect_and_deduplicate_reversed_segments() -> None:
    """Identical or reversed overlapping segments are detected and deduplicated."""
    segs = [
        ((0.0, 0.0), (10.0, 0.0)),
        ((10.0, 0.0), (0.0, 0.0)),  # reversed duplicate
        ((10.0, 0.0), (10.0, 10.0)),
        ((5.0, 5.0), (5.0, 5.0)),  # zero-length
    ]
    unique = deduplicate_polylines(segs, tolerance=0.01)
    assert len(unique) == 2

    sq1 = Shape(geometry=Polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]))
    sq2 = Shape(geometry=Polygon([(10.0, 0.0), (20.0, 0.0), (20.0, 10.0), (10.0, 10.0)]))
    dup_count, locs = detect_duplicate_segments(shapes=[sq1, sq2], tolerance=0.01)
    assert dup_count == 1
    assert locs[0][0] == 10.0


def test_run_preflight_check_catches_specks_gaps_thin_walls_and_dupes() -> None:
    """Preflight filters specks, closes tiny stroke gaps, flags thin walls & dupes."""
    outer = Shape(
        geometry=Polygon([(0.0, 0.0), (100.0, 0.0), (100.0, 50.0), (0.0, 50.0)]),
        shape_id="main",
        metadata={"layer": "CUT"},
    )
    speck = Shape(
        geometry=Polygon([(10.0, 10.0), (10.2, 10.0), (10.2, 10.2), (10.0, 10.2)]),
        shape_id="dust",
        metadata={"layer": "CUT"},
    )
    sliver = Shape(
        geometry=Polygon([(20.0, 20.0), (30.0, 20.0), (30.0, 20.3), (20.0, 20.3)]),
        shape_id="thin_bridge",
        metadata={"layer": "CUT"},
    )
    shared = Shape(
        geometry=Polygon([(100.0, 0.0), (140.0, 0.0), (140.0, 50.0), (100.0, 50.0)]),
        shape_id="neighbor",
        metadata={"layer": "CUT"},
    )
    near_closed = CenterlineStroke(
        stroke_id="s0",
        points=np.array([[5.0, 5.0], [15.0, 5.0], [15.0, 15.0], [5.0, 15.0], [5.2, 5.1]]),
        closed=False,
    )

    report = run_preflight_check(
        shapes=[outer, speck, sliver, shared],
        strokes=[near_closed],
        target_width_mm=140.0,
        min_speck_area_mm2=0.5,
        min_wall_mm=0.8,
        close_gap_tol_mm=0.5,
    )
    assert report.removed_specks == 1
    assert report.thin_wall_count == 1
    assert report.closed_gaps == 1
    assert report.duplicate_segments_found == 1
    assert report.clean_strokes[0].closed is True
    assert "Preflight:" in report.summary_line()
