"""Unit tests for R2010 millimeter DXF export."""

from __future__ import annotations

from pathlib import Path

import ezdxf
import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from engine.data import Shape
from engine.export import FABRICATION_DXF_ACI, export_fabrication_dxf
from engine.geometry import CenterlineStroke


def test_export_and_reopen_fabrication_dxf(tmp_path: Path) -> None:
    """Exported DXF uses R2010, mm INSUNITS=4, named layers, circles, and inside-out order."""
    outer = Shape(
        geometry=Polygon(
            shell=[(0.0, 0.0), (200.0, 0.0), (200.0, 100.0), (0.0, 100.0)],
            holes=[[(30.0, 20.0), (70.0, 20.0), (70.0, 80.0), (30.0, 80.0)]],
        ),
        shape_id="frame",
    )
    dot = Shape(
        geometry=Point(120.0, 50.0).buffer(5.0),
        shape_id="dot_0",
        shape_type="halftone_dot",
        metadata={"circle": [120.0, 50.0, 5.0]},
    )
    stroke = CenterlineStroke(
        stroke_id="s0",
        points=np.array([[10.0, 10.0], [50.0, 15.0], [90.0, 10.0]]),
        closed=False,
    )

    out_dxf = tmp_path / "cut.dxf"
    export_fabrication_dxf(
        {"CUT": [outer], "ENGRAVE": [dot]},
        out_dxf,
        target_width_mm=100.0,
        cut_margin_mm=2.0,
        score_strokes=[stroke],
        calibration_square_mm=10.0,
    )

    doc = ezdxf.readfile(str(out_dxf))
    assert doc.dxfversion == "AC1024"  # R2010
    assert doc.header["$INSUNITS"] == 4  # millimeters
    for layer_name in ("CUT", "SCORE", "ENGRAVE", "CALIBRATION"):
        assert layer_name in doc.layers
        assert doc.layers.get(layer_name).color == FABRICATION_DXF_ACI[layer_name]

    msp = doc.modelspace()
    circles = list(msp.query("CIRCLE"))
    assert len(circles) == 1
    assert circles[0].dxf.layer == "ENGRAVE"
    assert circles[0].dxf.radius == pytest.approx(2.5)  # 5.0 * (100 / 200)

    lwpolys = list(msp.query("LWPOLYLINE"))
    cut_polys = [p for p in lwpolys if p.dxf.layer == "CUT"]
    score_polys = [p for p in lwpolys if p.dxf.layer == "SCORE"]
    assert len(cut_polys) == 2  # hole + exterior
    assert len(score_polys) == 1
    assert score_polys[0].closed is False

    with pytest.raises(ValueError, match="target_width_mm"):
        export_fabrication_dxf([outer], tmp_path / "bad.dxf", target_width_mm=0.0)
