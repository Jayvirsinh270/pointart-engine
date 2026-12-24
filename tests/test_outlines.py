"""Unit tests for Step 1 vector outline-dot extraction and editing."""

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pytest

from engine.export import export_outlines_to_svg
from engine.geometry import (
    OutlineDocument,
    OutlinePath,
    catmull_rom_to_bezier,
    image_to_outlines,
)

SVG_NS = "{http://www.w3.org/2000/svg}"


def test_image_to_outlines_extracts_character_regions_and_dots() -> None:
    """image_to_outlines extracts clean region & detail paths with evenly spaced dots."""
    img = np.full((240, 240, 3), (240, 245, 250), dtype=np.uint8)
    cv2.circle(img, (120, 120), 65, (45, 30, 25), -1)   # Hair
    cv2.circle(img, (120, 130), 48, (240, 200, 170), -1)  # Face
    cv2.circle(img, (102, 125), 6, (25, 25, 25), -1)   # Eye L
    cv2.circle(img, (138, 125), 6, (25, 25, 25), -1)   # Eye R

    doc = image_to_outlines(img, num_regions=5, dot_spacing=12.0)
    assert isinstance(doc, OutlineDocument)
    assert len(doc.paths) >= 3
    assert doc.total_dots > 30
    assert all(isinstance(p, OutlinePath) for p in doc.paths)
    assert all(p.point_set.coordinate_system == "cartesian_2d" for p in doc.paths)


def test_outline_document_warp_moves_local_dots_non_destructively() -> None:
    """Warping hair outline dots moves local dots while leaving distant paths unchanged."""
    img = np.full((180, 180, 3), 240, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (80, 80), (40, 40, 180), -1)
    cv2.rectangle(img, (110, 110), (160, 160), (40, 180, 40), -1)

    doc = image_to_outlines(img, num_regions=3, dot_spacing=15.0, include_detail_strokes=False)
    assert len(doc.paths) >= 2

    target_pt = doc.paths[0].point_set.points[0]
    warped, affected = doc.warp_points(
        float(target_pt[0]),
        float(target_pt[1]),
        dx=10.0,
        dy=-8.0,
        radius=25.0,
        target_path_index=0,
    )
    assert affected == [0]
    assert not np.allclose(
        warped.paths[0].point_set.points,
        doc.paths[0].point_set.points,
    )
    if len(doc.paths) > 1:
        assert np.allclose(
            warped.paths[1].point_set.points,
            doc.paths[1].point_set.points,
        )


def test_export_outlines_to_svg_round_trip(tmp_path: Path) -> None:
    """OutlineDocument exports as layered SVG paths that reopen cleanly."""
    img = np.full((140, 180, 3), 240, dtype=np.uint8)
    cv2.circle(img, (90, 70), 40, (200, 70, 50), -1)
    doc = image_to_outlines(img, num_regions=3, dot_spacing=14.0)

    svg_path = tmp_path / "outlines.svg"
    export_outlines_to_svg(doc, svg_path)
    assert svg_path.exists()

    root = ET.parse(svg_path).getroot()
    paths = root.findall(f".//{SVG_NS}path")
    assert len(paths) == len(doc.paths)


def test_outlines_validation_errors() -> None:
    """Invalid num_regions, detail_tolerance, or dot_spacing raise ValueError."""
    img = np.full((60, 60, 3), 200, dtype=np.uint8)
    with pytest.raises(ValueError, match="num_regions"):
        image_to_outlines(img, num_regions=1)
    with pytest.raises(ValueError, match="detail_tolerance"):
        image_to_outlines(img, detail_tolerance=0.0)
    with pytest.raises(ValueError, match="dot_spacing"):
        image_to_outlines(img, dot_spacing=-5.0)


def test_catmull_rom_to_bezier_segments() -> None:
    """Catmull-Rom generates one cubic Bezier segment per polyline edge."""
    pts = np.array([[0.0, 0.0], [10.0, 5.0], [20.0, 0.0], [30.0, 8.0]])
    open_segs = catmull_rom_to_bezier(pts, closed=False)
    closed_segs = catmull_rom_to_bezier(pts, closed=True)
    assert len(open_segs) == 3
    assert len(closed_segs) == 4


def test_outline_document_insert_and_remove_dot() -> None:
    """insert_point_near adds a dot onto a segment; remove_point_near deletes a dot."""
    from engine.data import PointSet

    path = OutlinePath(
        path_id="hair_strand",
        point_set=PointSet(points=[[0.0, 0.0], [20.0, 0.0], [40.0, 10.0]]),
        closed=False,
    )
    doc = OutlineDocument(paths=(path,), image_size=(100, 100))

    added_doc, added = doc.insert_point_near(10.0, 1.0, max_distance=10.0)
    assert added
    assert added_doc.total_dots == 4

    removed_doc, removed = added_doc.remove_point_near(10.0, 0.0, max_distance=10.0)
    assert removed
    assert removed_doc.total_dots == 3
