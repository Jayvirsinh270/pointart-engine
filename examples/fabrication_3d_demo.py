"""Milestone 4 demo: Photo/Cartoon -> Watertight Binary STL (Keychain Sign & Cookie Cutter)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.export import export_mesh_to_binary_stl, read_binary_stl_info
from engine.geometry import build_fabrication_3d
from engine.pipeline import PipelineConfig, run_photo_cutout_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 3D printable STLs from an image.")
    parser.add_argument("input", type=Path, help="Input image path.")
    parser.add_argument(
        "--model",
        type=str,
        default="isnet-anime",
        choices=("isnet-general-use", "isnet-anime", "u2net"),
    )
    parser.add_argument("--width-mm", type=float, default=70.0)
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    res = run_photo_cutout_pipeline(
        args.input,
        PipelineConfig(use_smart_cutout=True, cutout_model=args.model, include_score_lines=False),
    )
    cut_shapes = res.cutout_layers.get("CUT", [])
    engrave_shapes = res.cutout_layers.get("ENGRAVE", [])
    if not cut_shapes:
        print("No subject detected:", res.warnings)
        sys.exit(1)

    for preset in ("keychain_sign", "cookie_cutter"):
        fab3d = build_fabrication_3d(
            cut_shapes,
            engrave_shapes,
            preset=preset,
            target_width_mm=args.width_mm,
        )
        stl_path = args.out_dir / f"{args.input.stem}_{preset}_{int(args.width_mm)}mm.stl"
        export_mesh_to_binary_stl(fab3d.mesh, stl_path)
        info = read_binary_stl_info(stl_path)
        sx, sy, sz = info.size_mm
        print(
            f"{preset}: {stl_path.name} | tris={info.triangle_count} | "
            f"size={sx:.1f}x{sy:.1f}x{sz:.1f} mm | watertight={fab3d.all_watertight} | "
            f"valid_bytes={info.is_size_valid}"
        )


if __name__ == "__main__":
    main()
