"""Step 1 demo: reconstruct a detailed 2D image using detail-aware points + Delaunay mesh.

Usage examples:
    python examples/image_to_point_mesh_demo.py --no-show
    python examples/image_to_point_mesh_demo.py --input photo.png --points 4000
    python examples/image_to_point_mesh_demo.py --points 3500 --output-svg mesh.svg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.export import export_point_mesh_to_svg
from engine.geometry import image_to_point_mesh


def build_complex_test_image() -> np.ndarray:
    """Create a rich, multi-tone synthetic scene with fine details and gradients."""
    height, width = 360, 640
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # Sunset gradient sky
    for y in range(230):
        t = y / 230.0
        img[y, :, 0] = int(35 + 210 * t)
        img[y, :, 1] = int(45 + 125 * t)
        img[y, :, 2] = int(115 - 50 * t)

    # Water reflection gradient
    for y in range(230, height):
        t = (y - 230) / float(height - 230)
        img[y, :, 0] = int(20 + 25 * (1.0 - t))
        img[y, :, 1] = int(75 + 45 * (1.0 - t))
        img[y, :, 2] = int(145 - 35 * t)

    # Sun + soft halo
    cv2.circle(img, (470, 125), 52, (255, 225, 130), thickness=-1)
    cv2.circle(img, (470, 125), 34, (255, 245, 200), thickness=-1)

    # Layered mountains
    mtn_far = np.array([[0, 230], [110, 130], [230, 200], [370, 110], [520, 205], [640, 150], [640, 230]])
    cv2.fillPoly(img, [mtn_far], (85, 75, 110))
    mtn_near = np.array([[0, 230], [90, 165], [210, 230], [310, 155], [460, 230], [0, 230]])
    cv2.fillPoly(img, [mtn_near], (45, 50, 75))

    # Sailboat silhouette + bright sail + cabin window detail
    cv2.fillPoly(img, [np.array([[180, 275], [300, 275], [282, 298], [198, 298]])], (120, 60, 35))
    cv2.fillPoly(img, [np.array([[240, 272], [240, 195], [295, 265]])], (248, 248, 245))
    cv2.circle(img, (240, 286), 5, (255, 210, 90), thickness=-1)
    return img


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the image-to-PointMesh demo."""
    parser = argparse.ArgumentParser(
        description="Reconstruct a 2D image as a detail-aware Delaunay PointMesh."
    )
    parser.add_argument("--input", type=Path, default=None, help="Optional input image path.")
    parser.add_argument("--points", type=int, default=3500, help="Target sample point count.")
    parser.add_argument("--edge-weight", type=float, default=0.78, help="Detail density weight [0..1].")
    parser.add_argument("--output-svg", type=Path, default=None, help="Optional output SVG path.")
    parser.add_argument("--no-show", action="store_true", help="Skip Matplotlib preview window.")
    return parser.parse_args()


def main() -> None:
    """Run image-to-PointMesh reconstruction and optionally export SVG / show preview."""
    args = parse_args()
    source = args.input if args.input is not None else build_complex_test_image()

    mesh = image_to_point_mesh(
        source,
        point_count=args.points,
        edge_weight=args.edge_weight,
    )
    print(
        f"Reconstructed PointMesh: image={mesh.image_size} | "
        f"points={len(mesh.point_set)} | triangles={mesh.triangle_count}"
    )

    if args.output_svg is not None:
        svg_path = export_point_mesh_to_svg(mesh, args.output_svg)
        print(f"Exported PointMesh SVG to {svg_path}")

    if not args.no_show:
        fig, ax = plt.subplots(figsize=(12, 6.75), dpi=120)
        pts = mesh.point_set.points
        polys = pts[mesh.triangles]
        colors = mesh.face_colors.astype(np.float64) / 255.0
        collection = PolyCollection(polys, facecolors=colors, edgecolors=colors, linewidths=0.4)
        ax.add_collection(collection)
        ax.autoscale_view()
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(
            f"PointMesh Reconstruction ({len(mesh.point_set)} pts, {mesh.triangle_count} triangles)"
        )
        fig.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
