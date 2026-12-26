"""CLI demo: Full-frame wallpaper/photo -> CLAHE Halftone Wood Plaque SVG + preview PNG."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.export import export_fabrication_svg
from engine.image import generate_wood_plaque


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a halftone Wood Plaque laser SVG.")
    parser.add_argument("input", type=Path, help="Input photo/wallpaper path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("wood_plaque_150mm.svg"),
        help="Output SVG file path.",
    )
    parser.add_argument("--width-mm", type=float, default=150.0, help="Target plaque width (mm).")
    parser.add_argument("--cols", type=int, default=120, help="Halftone dot columns.")
    parser.add_argument("--hole", action="store_true", help="Add top hanging hole.")
    parser.add_argument("--preview", type=Path, default=None, help="Optional preview PNG path.")
    args = parser.parse_args()

    plaque = generate_wood_plaque(
        args.input,
        dot_columns=args.cols,
        hanging_hole=args.hole,
    )
    export_fabrication_svg(
        plaque.all_layers,
        args.output,
        target_width_mm=args.width_mm,
        cut_margin_mm=0.0,
        score_strokes=plaque.score_strokes if plaque.score_strokes else None,
        fit_bezier=True,
        calibration_square_mm=10.0,
    )
    if args.preview is not None:
        Image.fromarray(plaque.preview_rgb).save(args.preview)
        print(f"Preview: {args.preview.resolve()}")
    print(
        f"Wrote: {args.output.resolve()} ({args.output.stat().st_size} bytes) | "
        f"dots={plaque.metadata['dot_count']} | SCORE={plaque.metadata['score_count']}"
    )


if __name__ == "__main__":
    main()
