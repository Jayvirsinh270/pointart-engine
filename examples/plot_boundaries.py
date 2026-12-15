"""Phase 4 demo: extract and visualize 2D shape boundaries from points and masks.

Usage examples:
    python examples/plot_boundaries.py
    python examples/plot_boundaries.py --mode points --ratio 0.25
    python examples/plot_boundaries.py --mode mask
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

from engine.data import PointSet
from engine.geometry import extract_cluster_boundaries, extract_mask_contours
from engine.spatial import cluster_points_dbscan
from engine.visualization import plot_boundaries


def build_shaped_point_set(seed: int = 42) -> PointSet:
    """Create sample point clouds representing a crescent and a rectangle."""
    rng = np.random.default_rng(seed)

    # Crescent points (outer circle minus offset inner circle)
    cand_x = rng.uniform(1.0, 7.0, size=1500)
    cand_y = rng.uniform(1.5, 7.5, size=1500)
    in_outer = (cand_x - 4.0) ** 2 + (cand_y - 4.5) ** 2 <= 2.5**2
    in_inner = (cand_x - 5.0) ** 2 + (cand_y - 4.5) ** 2 <= 1.8**2
    crescent = np.column_stack((cand_x[in_outer & ~in_inner], cand_y[in_outer & ~in_inner]))

    # Rounded/rectangular block on the right
    rect_x = rng.uniform(9.5, 14.5, size=250)
    rect_y = rng.uniform(2.5, 6.5, size=250)
    rectangle = np.column_stack((rect_x, rect_y))

    return PointSet(
        points=np.vstack((crescent, rectangle)),
        metadata={"method": "demo_shaped_points", "seed": seed},
    )


def build_demo_mask() -> np.ndarray:
    """Create a 200x360 binary mask with a ring (outer + hole) and a triangle."""
    mask = np.zeros((200, 360), dtype=np.uint8)
    cv2.circle(mask, (110, 100), 65, 255, thickness=-1)
    cv2.circle(mask, (110, 100), 30, 0, thickness=-1)
    triangle = np.array([[220, 160], [285, 40], [335, 155]], dtype=np.int32)
    cv2.fillPoly(mask, [triangle], 255)
    return mask


def parse_args() -> argparse.Namespace:
    """Parse command-line options for Phase 4 boundary demo."""
    parser = argparse.ArgumentParser(
        description="Extract and visualize 2D boundaries from points or a binary mask."
    )
    parser.add_argument(
        "--mode",
        choices=("points", "mask"),
        default="points",
        help="Boundary extraction mode (default: points).",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.25,
        help="Concave hull ratio in [0.0, 1.0] for --mode points (default: 0.25).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Skip opening an interactive Matplotlib window.",
    )
    return parser.parse_args()


def main() -> None:
    """Run boundary extraction and plot the resulting validated shapes."""
    args = parse_args()

    if args.mode == "points":
        points = build_shaped_point_set()
        clusters = cluster_points_dbscan(points, eps=0.55, min_samples=5)
        results = extract_cluster_boundaries(clusters, ratio=args.ratio)
        shapes = [shape for res in results for shape in res.shapes]
        warnings = [w for res in results for w in res.warnings]
        print(f"Points: {len(points)} | Clusters: {clusters.cluster_count} | Shapes: {len(shapes)}")
        for warning in warnings:
            print(f"Warning: {warning}")

        plot_boundaries(
            shapes,
            point_set=points,
            title=f"Concave Hull Boundaries ({len(shapes)} shapes, ratio={args.ratio})",
            clean=True,
            show=not args.no_show,
        )
    else:
        mask = build_demo_mask()
        result = extract_mask_contours(mask, min_area=10.0, flip_y=True)
        print(f"Mask shape: {mask.shape} | Extracted contours: {len(result.shapes)}")
        for warning in result.warnings:
            print(f"Warning: {warning}")

        plot_boundaries(
            result.shapes,
            title=f"Mask Contour Boundaries ({len(result.shapes)} shapes)",
            clean=True,
            show=not args.no_show,
        )


if __name__ == "__main__":
    main()
