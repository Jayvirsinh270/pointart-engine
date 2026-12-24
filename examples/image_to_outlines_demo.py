"""Step 1 demo: extract editable dot-connected character outlines from a 2D image.

Usage examples:
    python examples/image_to_outlines_demo.py --no-show
    python examples/image_to_outlines_demo.py --input character.png --regions 12
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.export import export_outlines_to_svg
from engine.geometry import image_to_outlines


def build_demo_character_image() -> np.ndarray:
    """Create a simple character portrait (hair, face, eyes, smile, shirt) for testing."""
    img = np.full((420, 420, 3), (235, 242, 250), dtype=np.uint8)
    # Shirt / shoulders
    cv2.ellipse(img, (210, 405), (120, 95), 0, 180, 360, (55, 110, 185), -1)
    # Neck
    cv2.rectangle(img, (185, 280), (235, 335), (235, 195, 165), -1)
    # Hair back
    cv2.ellipse(img, (210, 175), (95, 105), 0, 0, 360, (45, 30, 25), -1)
    # Face
    cv2.ellipse(img, (210, 200), (72, 88), 0, 0, 360, (245, 205, 175), -1)
    # Hair bangs on top
    bangs = np.array([[135, 165], [160, 105], [210, 88], [265, 105], [285, 165], [245, 145], [210, 160], [175, 145]])
    cv2.fillPoly(img, [bangs], (45, 30, 25))
    # Eyes + smile
    cv2.circle(img, (182, 198), 8, (30, 30, 35), -1)
    cv2.circle(img, (238, 198), 8, (30, 30, 35), -1)
    cv2.ellipse(img, (210, 232), (26, 14), 0, 15, 165, (180, 65, 70), 4)
    return img


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract editable dot-connected vector outlines from a 2D image."
    )
    parser.add_argument("--input", type=Path, default=None, help="Optional input image path.")
    parser.add_argument("--regions", type=int, default=8, help="Number of color regions.")
    parser.add_argument("--spacing", type=float, default=14.0, help="Max dot spacing in px.")
    parser.add_argument("--output-svg", type=Path, default=None, help="Optional output SVG.")
    parser.add_argument("--no-show", action="store_true", help="Skip Matplotlib preview.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.input if args.input is not None else build_demo_character_image()

    doc = image_to_outlines(
        source,
        num_regions=args.regions,
        dot_spacing=args.spacing,
    )
    print(
        f"Extracted OutlineDocument: image={doc.image_size} | "
        f"paths={len(doc.paths)} | total_editable_dots={doc.total_dots}"
    )

    if args.output_svg is not None:
        svg_path = export_outlines_to_svg(doc, args.output_svg)
        print(f"Exported Outlines SVG to {svg_path}")

    if not args.no_show:
        fig, ax = plt.subplots(figsize=(8, 8), dpi=120)
        for outline in doc.paths:
            pts = outline.point_set.points
            sr, sg, sb = outline.stroke_color
            stroke = (sr / 255.0, sg / 255.0, sb / 255.0)
            if outline.fill_color is not None and outline.closed:
                fr, fg, fb = outline.fill_color
                ax.fill(pts[:, 0], pts[:, 1], color=(fr / 255.0, fg / 255.0, fb / 255.0), alpha=0.45)
            xs = np.append(pts[:, 0], pts[0, 0]) if outline.closed else pts[:, 0]
            ys = np.append(pts[:, 1], pts[0, 1]) if outline.closed else pts[:, 1]
            ax.plot(xs, ys, color=stroke, linewidth=1.2)
            ax.scatter(pts[:, 0], pts[:, 1], s=10, color="#1f77b4", zorder=3)

        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Editable Vector Outlines ({len(doc.paths)} paths, {doc.total_dots} dots)")
        fig.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
