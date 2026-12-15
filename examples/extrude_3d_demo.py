"""Phase 10 demo: extrude 2D object parts with authored depths into 3D meshes.

Usage examples:
    python examples/extrude_3d_demo.py
    python examples/extrude_3d_demo.py --prompt bird --no-show
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.generation import generate_grid_points
from engine.geometry import extrude_shape_to_mesh
from engine.procedural import build_scene_from_prompt

AUTHORED_DEPTHS: dict[str, tuple[float, float]] = {
    "body": (1.2, 0.0),
    "head": (1.0, 0.1),
    "beak": (0.5, 0.35),
    "wing": (0.4, 1.1),
    "tail": (0.35, 0.4),
    "walls": (2.5, 0.0),
    "roof": (2.9, -0.2),
    "door": (0.3, 2.45),
    "window_left": (0.25, 2.45),
    "window_right": (0.25, 2.45),
}


def parse_args() -> argparse.Namespace:
    """Parse command-line options for Phase 10 3D extrusion demo."""
    parser = argparse.ArgumentParser(
        description="Extrude 2D PointArt shapes with authored depths into 3D meshes."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="house",
        help="Object to build and extrude (default: house).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Skip opening an interactive Matplotlib 3D viewer window.",
    )
    return parser.parse_args()


def main() -> None:
    """Build 2D parts on the dot grid, extrude with authored depths, and inspect in 3D."""
    args = parse_args()
    grid = generate_grid_points(count=3600, bounds=(0.0, 0.0, 16.0, 9.0))
    scene = build_scene_from_prompt(args.prompt, grid)

    fig = plt.figure(figsize=(10, 7), dpi=120)
    ax = fig.add_subplot(111, projection="3d")

    for shape in scene.shapes:
        depth, z_offset = AUTHORED_DEPTHS.get(shape.shape_id, (1.0, 0.0))
        mesh = extrude_shape_to_mesh(shape, depth=depth, z_offset=z_offset)
        watertight = mesh.is_watertight_manifold()
        print(
            f"[{shape.shape_id}] vertices={mesh.vertex_count} | "
            f"faces={mesh.face_count} | watertight={watertight} | "
            f"depth={depth}, z={z_offset}"
        )

        color = str(shape.style.get("fill", "#1f77b4"))
        ax.plot_trisurf(
            mesh.vertices[:, 0],
            mesh.vertices[:, 1],
            mesh.vertices[:, 2],
            triangles=mesh.faces,
            color=color,
            alpha=0.85,
            edgecolor="#222222",
            linewidth=0.25,
        )

    ax.set_title(f"PointArt 3D Extrusion Preview ({args.prompt})")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z (Authored Depth)")
    ax.set_box_aspect((16, 9, 4))
    fig.tight_layout()

    if not args.no_show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
