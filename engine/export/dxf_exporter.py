"""Millimeter-scaled R2010 DXF exporter for CNC, laser cutters, and CAD tools."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from engine.data.shape import Shape
from engine.export.svg_exporter import (
    _normalize_fabrication_layers,
    _offset_cut_shapes_mm,
)
from engine.geometry.centerline import CenterlineStroke
from engine.geometry.path_order import (
    optimize_score_stroke_order,
    order_cut_shapes_inside_out,
)

# AutoCAD Color Index (ACI) layer conventions: CUT=White/Black(7), SCORE=Red(1), ENGRAVE=Blue(5)
FABRICATION_DXF_ACI: dict[str, int] = {
    "CUT": 7,
    "SCORE": 1,
    "ENGRAVE": 5,
    "CALIBRATION": 3,
}


def export_fabrication_dxf(
    shapes_or_layers: Sequence[Shape] | Mapping[str, Sequence[Shape]],
    output_path: str | Path,
    *,
    target_width_mm: float = 100.0,
    cut_margin_mm: float = 0.0,
    score_strokes: Sequence[CenterlineStroke] | None = None,
    default_layer: str = "CUT",
    optimize_order: bool = True,
    calibration_square_mm: float | None = None,
) -> Path:
    """Export fabrication layers and SCORE strokes to an ``R2010`` millimeter DXF.

    Sets ``$INSUNITS = 4`` (millimeters), keeps coordinates Y-up (CAD convention),
    applies inside-out ``CUT`` ordering and reversible Nearest-Neighbor ``SCORE``
    ordering when ``optimize_order=True``, and writes native ``CIRCLE`` entities for
    halftone dots.
    """
    import ezdxf

    if (
        isinstance(target_width_mm, bool)
        or not isinstance(target_width_mm, (int, float))
        or not math.isfinite(target_width_mm)
        or target_width_mm <= 0.0
    ):
        raise ValueError(f"target_width_mm must be > 0, got {target_width_mm!r}.")
    if (
        isinstance(cut_margin_mm, bool)
        or not isinstance(cut_margin_mm, (int, float))
        or not math.isfinite(cut_margin_mm)
        or cut_margin_mm < 0.0
    ):
        raise ValueError(f"cut_margin_mm must be >= 0, got {cut_margin_mm!r}.")

    layers = _normalize_fabrication_layers(shapes_or_layers, default_layer=default_layer)
    strokes = list(score_strokes) if score_strokes else []
    all_shapes = [s for group in layers.values() for s in group]
    if not all_shapes and not strokes:
        raise ValueError(
            "Cannot export DXF: at least one Shape or SCORE stroke is required."
        )

    bounds_list = [s.bounds for s in all_shapes]
    for st in strokes:
        pts = st.points
        bounds_list.append(
            (float(np.min(pts[:, 0])), float(np.min(pts[:, 1])), float(np.max(pts[:, 0])), float(np.max(pts[:, 1])))
        )
    art_min_x = min(b[0] for b in bounds_list)
    art_max_x = max(b[2] for b in bounds_list)
    raw_w = max(art_max_x - art_min_x, 1e-9)
    scale = float(target_width_mm) / raw_w

    if cut_margin_mm > 0.0 and "CUT" in layers:
        layers["CUT"] = _offset_cut_shapes_mm(
            layers["CUT"],
            margin_raw_units=float(cut_margin_mm) / scale,
        )
        all_shapes = [s for group in layers.values() for s in group]
        bounds_list = [s.bounds for s in all_shapes]
        for st in strokes:
            pts = st.points
            bounds_list.append(
                (float(np.min(pts[:, 0])), float(np.min(pts[:, 1])), float(np.max(pts[:, 0])), float(np.max(pts[:, 1])))
            )

    min_x = min(b[0] for b in bounds_list)
    min_y = min(b[1] for b in bounds_list)

    if optimize_order:
        if "CUT" in layers:
            layers["CUT"] = order_cut_shapes_inside_out(layers["CUT"])
        if strokes:
            strokes = optimize_score_stroke_order(strokes).strokes

    doc = ezdxf.new(dxfversion="R2010")
    doc.header["$INSUNITS"] = 4  # millimeters
    msp = doc.modelspace()

    def _ensure_layer(name: str) -> None:
        if name not in doc.layers:
            doc.layers.new(
                name=name,
                dxfattribs={"color": FABRICATION_DXF_ACI.get(name, 7)},
            )

    def _to_mm(x: float, y: float) -> tuple[float, float]:
        return ((float(x) - min_x) * scale, (float(y) - min_y) * scale)

    for layer_name, layer_shapes in layers.items():
        _ensure_layer(layer_name)
        for shape in layer_shapes:
            circle_meta = shape.metadata.get("circle")
            if isinstance(circle_meta, (list, tuple)) and len(circle_meta) == 3:
                cx, cy = _to_mm(float(circle_meta[0]), float(circle_meta[1]))
                r_mm = float(circle_meta[2]) * scale
                msp.add_circle((cx, cy), radius=r_mm, dxfattribs={"layer": layer_name})
                continue

            for poly in shape.polygons():
                # Emit interior holes first so cutters release inner parts before perimeter.
                for hole in poly.interiors:
                    pts_mm = [_to_mm(x, y) for x, y in hole.coords[:-1]]
                    if len(pts_mm) >= 3:
                        msp.add_lwpolyline(
                            pts_mm,
                            close=True,
                            dxfattribs={"layer": layer_name},
                        )
                ext_mm = [_to_mm(x, y) for x, y in poly.exterior.coords[:-1]]
                if len(ext_mm) >= 3:
                    msp.add_lwpolyline(
                        ext_mm,
                        close=True,
                        dxfattribs={"layer": layer_name},
                    )

    if strokes:
        _ensure_layer("SCORE")
        for st in strokes:
            pts_mm = [_to_mm(float(x), float(y)) for x, y in st.points]
            if len(pts_mm) >= 2:
                msp.add_lwpolyline(
                    pts_mm,
                    close=st.closed,
                    dxfattribs={"layer": "SCORE"},
                )

    if calibration_square_mm is not None and calibration_square_mm > 0.0:
        _ensure_layer("CALIBRATION")
        cal = float(calibration_square_mm)
        y0 = -(cal + 4.0)
        sq = [(0.0, y0), (cal, y0), (cal, y0 + cal), (0.0, y0 + cal)]
        msp.add_lwpolyline(sq, close=True, dxfattribs={"layer": "CALIBRATION"})

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(target))
    return target
