"""Phase 5 demo: simplify, smooth, export layered SVG, and verify by reopening.

Usage examples:
    python examples/export_svg_demo.py
    python examples/export_svg_demo.py --tolerance 0.08 --iterations 2 --output out.svg
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.data import PointSet, Shape
from engine.export import export_shapes_to_svg
from engine.geometry import (
    extract_concave_hull_boundary,
    simplify_shape,
    smooth_shape_chaikin,
)


def build_noisy_circle_points(seed: int = 42) -> PointSet:
    """Create a ring-shaped point cloud for testing simplification and smoothing."""
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    radii = 3.0 + rng.normal(0.0, 0.15, size=180)
    xs = 5.0 + radii * np.cos(angles)
    ys = 5.0 + radii * np.sin(angles)
    return PointSet(points=np.column_stack((xs, ys)))


def parse_args() -> argparse.Namespace:
    """Parse command-line options for Phase 5 SVG export demo."""
    parser = argparse.ArgumentParser(
        description="Simplify and smooth a shape boundary, then export to SVG."
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.15,
        help="RDP simplification tolerance (default: 0.15).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=2,
        help="Chaikin smoothing iterations (default: 2).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output .svg path (uses a temporary file if omitted).",
    )
    return parser.parse_args()


def main() -> None:
    """Run boundary extraction -> simplify -> smooth -> SVG export -> reopen check."""
    args = parse_args()
    pts = build_noisy_circle_points()
    raw_res = extract_concave_hull_boundary(pts, ratio=0.25, shape_id="raw_blob")
    raw_shape = raw_res.shapes[0]

    simplified = simplify_shape(raw_shape, tolerance=args.tolerance)
    smoothed = smooth_shape_chaikin(simplified, iterations=args.iterations)

    raw_styled = Shape(
        geometry=raw_shape.geometry,
        shape_id="raw_outline",
        style={"fill": "none", "stroke": "#999999", "stroke_width": 0.05},
    )
    smooth_styled = Shape(
        geometry=smoothed.geometry,
        shape_id="smooth_shape",
        style={"fill": "#1f77b4", "fill_opacity": 0.25, "stroke": "#1f77b4", "stroke_width": 0.08},
    )

    layers = {
        "reference_raw": [raw_styled],
        "cleaned_shapes": [smooth_styled],
    }

    print(
        f"Vertices: raw={len(raw_shape.exterior_arrays()[0]) - 1} -> "
        f"simplified={len(simplified.exterior_arrays()[0]) - 1} -> "
        f"smoothed={len(smoothed.exterior_arrays()[0]) - 1}"
    )

    if args.output is not None:
        svg_path = export_shapes_to_svg(layers, args.output)
        tree = ET.parse(svg_path)
        root = tree.getroot()
        print(f"Exported and reopened SVG: {svg_path} (viewBox={root.attrib.get('viewBox')})")
    else:
        with tempfile.TemporaryDirectory() as tmp_dir:
            svg_path = export_shapes_to_svg(layers, Path(tmp_dir) / "demo.svg")
            tree = ET.parse(svg_path)
            root = tree.getroot()
            groups = [el.attrib.get("id") for el in root]
            print(f"Exported and reopened SVG cleanly | layers={groups} | viewBox={root.attrib.get('viewBox')}")


if __name__ == "__main__":
    main()
