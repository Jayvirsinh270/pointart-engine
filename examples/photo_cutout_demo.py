"""CLI demo: Smart AI Cutout (ONNX rembg) or GrabCut -> CUT + ENGRAVE + SCORE mm SVG."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.export import export_fabrication_svg
from engine.pipeline import PipelineConfig, run_photo_cutout_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Cut out a photo subject into mm SVG layers.")
    parser.add_argument("input", type=Path, help="Input photo path (PNG/JPG/WEBP).")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("photo_cutout_100mm.svg"),
        help="Destination fabrication SVG path.",
    )
    parser.add_argument("--width-mm", type=float, default=100.0, help="Target width in mm.")
    parser.add_argument(
        "--cut-margin-mm",
        type=float,
        default=0.0,
        help="Outward sticker/keychain cut bleed margin in mm.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="isnet-general-use",
        choices=("isnet-general-use", "isnet-anime", "u2net"),
        help="Smart AI ONNX model name.",
    )
    parser.add_argument("--no-ai", action="store_true", help="Force zero-dep GrabCut fallback.")
    parser.add_argument("--no-engrave", action="store_true", help="Skip solid ENGRAVE fills.")
    parser.add_argument("--no-score", action="store_true", help="Skip fine SCORE line tracing.")
    parser.add_argument("--laser-preview", type=Path, default=None, help="Optional PNG preview.")
    args = parser.parse_args()

    res = run_photo_cutout_pipeline(
        args.input,
        PipelineConfig(
            use_smart_cutout=not args.no_ai,
            cutout_model=args.model,
            include_engrave_details=not args.no_engrave,
            include_score_lines=not args.no_score,
        ),
    )
    if not res.cutout_layers and not res.score_strokes:
        print("No subject detected:", res.warnings)
        sys.exit(1)

    export_fabrication_svg(
        res.cutout_layers,
        args.output,
        target_width_mm=args.width_mm,
        cut_margin_mm=args.cut_margin_mm,
        score_strokes=res.score_strokes if res.score_strokes else None,
        fit_bezier=True,
        calibration_square_mm=10.0,
    )
    if args.laser_preview is not None and res.laser_preview_image is not None:
        Image.fromarray(res.laser_preview_image).save(args.laser_preview)
        print(f"Laser preview: {args.laser_preview.resolve()}")

    print(f"Wrote: {args.output.resolve()}")
    print(
        f"Backend: {res.cutout_backend} | "
        f"Layers: { {k: len(v) for k, v in res.cutout_layers.items()} } | "
        f"SCORE strokes: {len(res.score_strokes)} | cut_margin_mm={args.cut_margin_mm}"
    )
    if res.warnings:
        print("Warnings:", res.warnings)


if __name__ == "__main__":
    main()
