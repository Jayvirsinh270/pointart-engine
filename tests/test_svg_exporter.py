"""Unit tests for layered SVG vector export."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from shapely.geometry import Polygon

from engine.data import Shape
from engine.export import export_shapes_to_svg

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
