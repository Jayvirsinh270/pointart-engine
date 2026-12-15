"""Phase 6 demo: convert a high-contrast sketch image into contours, PointSets, and SVG.

Usage examples:
    python examples/sketch_to_svg_demo.py --no-show
    python examples/sketch_to_svg_demo.py --input my_sketch.png --output-svg sketch.svg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.export import export_shapes_to_svg
from engine.image import sketch_to_contours
from engine.visualization import plot_boundaries


def build_synthetic_sketch() -> np.ndarray:
    """Draw a simple high-contrast house-and-sun sketch (dark ink on white paper)."""
    canvas = np.full((400, 640, 3), 255, dtype=np.uint8)
    # House body
    cv2.rectangle(canvas, (150, 190), (370, 340), (20, 20, 20), thickness=-1)
    # Door cutout
    cv2.rectangle(canvas, (235, 260), (285, 340), (255, 255, 255), thickness=-1)
    # Roof
    roof = np.array([[130, 190], [260, 95], [390, 190]], dtype=np.int32)
    cv2.fillPoly(canvas, [roof], (20, 20, 20))
    # Sun
    cv2.circle(canvas, (510, 110), 45, (20, 20, 20), thickness=-1)
    return canvas


def parse_args() -> argparse.Namespace:
    """Parse command-line options for Phase 6 sketch extraction demo."""
    parser = argparse.ArgumentParser(
        description="Convert a sketch image into contours, PointSets, and optional SVG."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional path to a sketch image (uses a synthetic house sketch if omitted).",
    )
    parser.add_argument(
        "--method",
        choices=("otsu", "fixed", "canny"),
        default="otsu",
        help="Foreground mask extraction method (default: otsu).",
    )
    parser.add_argument(
        "--simplify",
        type=float,
        default=1.5,
        help="RDP simplification tolerance in pixels (default: 1.5).",
    )
    parser.add_argument(
        "--output-svg",
        type=Path,
        default=None,
        help="Optional output .svg path for the extracted sketch shapes.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Skip opening an interactive Matplotlib window.",
    )
    return parser.parse_args()


def main() -> None:
    """Extract contours from a sketch and display or export the result."""
    args = parse_args()
    source = args.input if args.input is not None else build_synthetic_sketch()

    result = sketch_to_contours(
        source,
        method=args.method,
        simplify_tolerance=args.simplify,
    )

    total_pts = sum(len(ps) for ps in result.point_sets)
    print(
        f"Mask: {result.mask.shape} | Shapes: {len(result.shapes)} | "
        f"Contour points: {total_pts} | method={args.method}"
    )
    for warning in result.warnings:
        print(f"Warning: {warning}")

    if args.output_svg is not None and result.shapes:
        svg_path = export_shapes_to_svg(result.shapes, args.output_svg)
        print(f"Exported sketch SVG to {svg_path}")

    if not args.no_show:
        plot_boundaries(
            result.shapes,
            title=f"Sketch Contours ({len(result.shapes)} shapes, {total_pts} pts)",
            clean=True,
            show=True,
        )


if __name__ == "__main__":
    main()
