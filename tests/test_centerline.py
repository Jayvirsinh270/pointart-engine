"""Unit tests for Milestone 2 single-line centerline tracing and SCORE export."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pytest

from engine.export import FABRICATION_LAYER_COLORS, export_fabrication_svg
from engine.geometry import (
    CenterlineResult,
    extract_sketch_centerlines,
    trace_skeleton_strokes,
)

SVG_NS = "{http://www.w3.org/2000/svg}"


def test_trace_cross_x_and_tee_produce_open_centerlines() -> None:
    """Thick T and X strokes thin cleanly to single-pixel centerlines with junctions."""
    mask = np.zeros((160, 240), dtype=np.uint8)
    # Thick T shape on left
    cv2.line(mask, (20, 40), (100, 40), 255, thickness=9)
    cv2.line(mask, (60, 40), (60, 120), 255, thickness=9)
    # Thick X shape on right
    cv2.line(mask, (140, 40), (220, 120), 255, thickness=9)
    cv2.line(mask, (220, 40), (140, 120), 255, thickness=9)

    res = trace_skeleton_strokes(mask, min_spur_px=6.0, min_stroke_px=12.0)
    assert isinstance(res, CenterlineResult)
    assert res.metadata["junction_count"] >= 2
    assert len(res.strokes) >= 5  # 3 arms for T + 4 arms for X (minus minor merges)
    assert all(not s.closed for s in res.strokes)
    assert all(s.layer == "SCORE" for s in res.strokes)


def test_trace_pure_circle_produces_closed_single_loop() -> None:
    """A hollow ring produces exactly ONE closed centerline stroke (not double-traced)."""
    mask = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(mask, (80, 80), 45, 255, thickness=8)

    res = trace_skeleton_strokes(mask, min_spur_px=5.0, min_stroke_px=20.0)
    assert len(res.strokes) == 1
    assert res.strokes[0].closed is True
    assert res.strokes[0].arc_length == pytest.approx(2.0 * np.pi * 45.0, rel=0.12)


def test_trace_gap_bridging_joins_broken_stroke() -> None:
    """cKDTree gap bridging merges two collinear segments separated by a small gap."""
    mask = np.zeros((80, 180), dtype=np.uint8)
    cv2.line(mask, (20, 40), (75, 40), 255, thickness=5)
    cv2.line(mask, (89, 40), (150, 40), 255, thickness=5)

    unbridged = trace_skeleton_strokes(mask, bridge_gap_px=0.0, min_stroke_px=10.0)
    bridged = trace_skeleton_strokes(mask, bridge_gap_px=18.0, min_stroke_px=10.0)
    assert len(unbridged.strokes) == 2
    assert len(bridged.strokes) == 1


def test_extract_sketch_centerlines_uneven_lighting_and_score_svg(tmp_path: Path) -> None:
    """Shadowed phone-style sketch traces cleanly and exports open red SCORE paths."""
    h, w = 180, 240
    xs = np.linspace(245.0, 105.0, w, dtype=np.float64)[None, :]
    paper = np.broadcast_to(xs, (h, w)).astype(np.uint8)
    img = np.stack((paper, paper, paper), axis=-1)
    # Dark pen lines drawn relative to local background illumination
    line_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.line(line_mask, (30, 50), (200, 50), 255, thickness=5)
    cv2.line(line_mask, (40, 120), (190, 120), 255, thickness=5)
    ink = np.clip(paper.astype(np.int16) - 85, 0, 255).astype(np.uint8)
    img[line_mask > 0] = np.stack((ink, ink, ink), axis=-1)[line_mask > 0]

    res = extract_sketch_centerlines(img, use_adaptive_lighting=True, dark_foreground=True)
    assert len(res.strokes) == 2

    out_svg = tmp_path / "score_only.svg"
    export_fabrication_svg({}, out_svg, target_width_mm=80.0, score_strokes=res.strokes)
    root = ET.parse(out_svg).getroot()
    score_group = root.find(f"{SVG_NS}g[@id='SCORE']")
    assert score_group is not None
    paths = score_group.findall(f"{SVG_NS}path")
    assert len(paths) == 2
    for p in paths:
        assert p.attrib["fill"] == "none"
        assert p.attrib["stroke"] == FABRICATION_LAYER_COLORS["SCORE"]
        assert "C " in p.attrib["d"]
        assert not p.attrib["d"].endswith("Z")
