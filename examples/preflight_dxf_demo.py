"""Milestone 3 demo: Preflight check + path ordering + R2010 mm DXF export & reopen verify."""

from __future__ import annotations

import sys
from pathlib import Path

import ezdxf
import numpy as np
from shapely.geometry import Polygon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.data import Shape
from engine.export import export_fabrication_dxf
from engine.geometry import (
    CenterlineStroke,
    optimize_score_stroke_order,
    run_preflight_check,
)


def main() -> None:
    outer = Shape(
        geometry=Polygon(
            shell=[(0.0, 0.0), (200.0, 0.0), (200.0, 120.0), (0.0, 120.0)],
            holes=[[(30.0, 30.0), (80.0, 30.0), (80.0, 90.0), (30.0, 90.0)]],
        ),
        shape_id="badge_outer",
        metadata={"layer": "CUT"},
    )
    inner = Shape(
        geometry=Polygon([(45.0, 45.0), (65.0, 45.0), (65.0, 75.0), (45.0, 75.0)]),
        shape_id="badge_island",
        metadata={"layer": "CUT"},
    )
    strokes = [
        CenterlineStroke("s0", np.array([[10.0, 10.0], [30.0, 10.0]])),
        CenterlineStroke("s1", np.array([[180.0, 100.0], [160.0, 100.0]])),
        CenterlineStroke("s2", np.array([[35.0, 10.0], [60.0, 10.0]])),
        CenterlineStroke("s3", np.array([[155.0, 100.0], [130.0, 100.0]])),
        CenterlineStroke("s4", np.array([[65.0, 10.0], [90.0, 10.0]])),
    ]

    report = run_preflight_check(shapes=[outer, inner], strokes=strokes, target_width_mm=100.0)
    opt = optimize_score_stroke_order(report.clean_strokes)

    out_dxf = Path("milestone3_cut.dxf")
    export_fabrication_dxf(
        {"CUT": report.clean_shapes},
        out_dxf,
        target_width_mm=100.0,
        score_strokes=opt.strokes,
        optimize_order=True,
        calibration_square_mm=10.0,
    )

    doc = ezdxf.readfile(str(out_dxf))
    print(report.summary_line())
    print(
        f"Score travel: {opt.raw_travel:.1f} -> {opt.optimized_travel:.1f} "
        f"({opt.reduction_pct:.1f}% faster)"
    )
    print(
        f"Wrote: {out_dxf.resolve()} | version={doc.dxfversion} | "
        f"INSUNITS={doc.header['$INSUNITS']} (mm) | "
        f"entities={len(list(doc.modelspace()))}"
    )


if __name__ == "__main__":
    main()
