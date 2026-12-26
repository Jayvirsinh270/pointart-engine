"""Unit tests for layered SVG vector export."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from shapely.geometry import Polygon

from engine.data import PointSet, Shape
from engine.export import (
    FABRICATION_LAYER_COLORS,
    export_fabrication_svg,
    export_outlines_to_svg,
    export_shapes_to_svg,
)
from engine.geometry import OutlineDocument, OutlinePath

SVG_NS = "{http://www.w3.org/2000/svg}"


def test_export_and_reopen_layered_svg(tmp_path: Path) -> None:
    """Exported SVG preserves layers, separate shape paths, holes, and styles."""
    outer_with_hole = Shape(
        geometry=Polygon(
            shell=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
            holes=[[(3.0, 3.0), (7.0, 3.0), (7.0, 7.0), (3.0, 7.0)]],
        ),
        shape_id="frame",
        style={"fill": "#ff5500", "stroke": "#000000", "stroke_width": 2.0},
    )
    triangle = Shape(
        geometry=Polygon([(12.0, 2.0), (16.0, 2.0), (14.0, 8.0)]),
        shape_id="tri",
        style={"fill": "none", "stroke": "#00aa88"},
    )

    out_svg = tmp_path / "nested" / "art.svg"
    result_path = export_shapes_to_svg(
        {"background": [outer_with_hole], "foreground": [triangle]},
        out_svg,
        viewbox_padding=1.0,
    )

    assert result_path == out_svg
    assert out_svg.exists()

    # Reopen and parse the SVG XML to verify structure and editability.
    tree = ET.parse(out_svg)
    root = tree.getroot()
    assert root.tag == f"{SVG_NS}svg"
    assert root.attrib["viewBox"] == "0 0 18.000 12.000"

    groups = root.findall(f"{SVG_NS}g")
    assert [g.attrib["id"] for g in groups] == ["background", "foreground"]

    bg_paths = groups[0].findall(f"{SVG_NS}path")
    assert len(bg_paths) == 1
    assert bg_paths[0].attrib["id"] == "frame"
    assert bg_paths[0].attrib["fill"] == "#ff5500"
    assert bg_paths[0].attrib["fill-rule"] == "evenodd"
    # Exterior + hole subpaths => two 'M' commands and two 'Z' commands.
    assert bg_paths[0].attrib["d"].count("M ") == 2
    assert bg_paths[0].attrib["d"].count("Z") == 2

    fg_paths = groups[1].findall(f"{SVG_NS}path")
    assert len(fg_paths) == 1
    assert fg_paths[0].attrib["id"] == "tri"
    assert fg_paths[0].attrib["stroke"] == "#00aa88"


def test_export_svg_validation(tmp_path: Path) -> None:
    """Empty shape input or invalid padding/precision raises explicit errors."""
    with pytest.raises(ValueError, match="at least one Shape"):
        export_shapes_to_svg([], tmp_path / "empty.svg")

    sq = Shape(geometry=Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]))
    with pytest.raises(ValueError, match="viewbox_padding"):
        export_shapes_to_svg([sq], tmp_path / "bad.svg", viewbox_padding=-1.0)

    with pytest.raises(ValueError, match="precision"):
        export_shapes_to_svg([sq], tmp_path / "bad2.svg", precision=-1)


def test_export_outlines_emits_cubic_beziers_and_evenodd(tmp_path: Path) -> None:
    """export_outlines_to_svg outputs true cubic Bezier C curves and fill-rule=evenodd."""
    angles = [i * (2.0 * 3.141592653589793 / 32) for i in range(32)]
    import math

    pts = [[50.0 + 30.0 * math.cos(a), 50.0 + 30.0 * math.sin(a)] for a in angles]
    doc = OutlineDocument(
        paths=(
            OutlinePath(
                path_id="circle_0",
                point_set=PointSet(points=pts),
                closed=True,
                stroke_color=(0, 0, 0),
                fill_color=(200, 100, 50),
                layer="regions",
            ),
        ),
        image_size=(100, 100),
    )
    out_svg = tmp_path / "outlines.svg"
    export_outlines_to_svg(doc, out_svg, fit_bezier=True, bezier_tolerance=0.5)

    root = ET.parse(out_svg).getroot()
    path_el = root.find(f".//{SVG_NS}path")
    assert path_el is not None
    assert path_el.attrib["fill-rule"] == "evenodd"
    assert "C " in path_el.attrib["d"]
    assert path_el.attrib["d"].endswith("Z")


def test_export_fabrication_svg_units_layers_and_calibration(tmp_path: Path) -> None:
    """export_fabrication_svg outputs mm units, matching viewBox, LightBurn colors, and Beziers."""
    frame = Shape(
        geometry=Polygon(
            shell=[(0.0, 0.0), (200.0, 0.0), (200.0, 100.0), (0.0, 100.0)],
            holes=[[(40.0, 20.0), (160.0, 20.0), (160.0, 80.0), (40.0, 80.0)]],
        ),
        shape_id="frame",
    )
    mark = Shape(
        geometry=Polygon([(90.0, 40.0), (110.0, 40.0), (100.0, 60.0)]),
        shape_id="logo_mark",
    )
    out_svg = tmp_path / "fab.svg"
    export_fabrication_svg(
        {"CUT": [frame], "ENGRAVE": [mark]},
        out_svg,
        target_width_mm=100.0,
        padding_mm=2.0,
        fit_bezier=True,
        calibration_square_mm=10.0,
    )

    root = ET.parse(out_svg).getroot()
    assert root.attrib["width"] == "104.000mm"
    assert root.attrib["height"] == "66.000mm"
    assert root.attrib["viewBox"] == "0 0 104.000 66.000"

    groups = {g.attrib["id"]: g for g in root.findall(f"{SVG_NS}g")}
    assert list(groups.keys()) == ["CUT", "ENGRAVE", "CALIBRATION"]

    cut_path = groups["CUT"].find(f"{SVG_NS}path")
    assert cut_path is not None
    assert cut_path.attrib["stroke"] == FABRICATION_LAYER_COLORS["CUT"]
    assert cut_path.attrib["fill"] == "none"
    assert cut_path.attrib["fill-rule"] == "evenodd"
    assert cut_path.attrib["d"].count("M ") == 2
    assert "C " in cut_path.attrib["d"]

    eng_path = groups["ENGRAVE"].find(f"{SVG_NS}path")
    assert eng_path is not None
    assert eng_path.attrib["fill"] == FABRICATION_LAYER_COLORS["ENGRAVE"]

    cal_rect = groups["CALIBRATION"].find(f"{SVG_NS}rect")
    assert cal_rect is not None
    assert cal_rect.attrib["width"] == "10.000"
    assert cal_rect.attrib["height"] == "10.000"

    with pytest.raises(ValueError, match="target_width_mm"):
        export_fabrication_svg([frame], tmp_path / "bad.svg", target_width_mm=0.0)


def test_export_fabrication_svg_cut_margin_mm_expands_sticker_bleed(tmp_path: Path) -> None:
    """cut_margin_mm adds physical bleed outward around CUT without shrinking artwork."""
    square = Shape(
        geometry=Polygon([(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]),
        shape_id="sq",
    )
    out_svg = tmp_path / "sticker.svg"
    export_fabrication_svg(
        {"CUT": [square]},
        out_svg,
        target_width_mm=50.0,
        padding_mm=2.0,
        cut_margin_mm=3.0,
        calibration_square_mm=None,
    )
    root = ET.parse(out_svg).getroot()
    # Original 50mm + 2*3mm margin + 2*2mm padding = 60.000mm
    assert root.attrib["width"] == "60.000mm"
    assert root.attrib["height"] == "60.000mm"

    with pytest.raises(ValueError, match="cut_margin_mm"):
        export_fabrication_svg([square], tmp_path / "bad_m.svg", cut_margin_mm=-1.0)
