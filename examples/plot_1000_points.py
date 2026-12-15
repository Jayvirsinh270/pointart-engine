"""Phase 1 demo: generate, save, reload, and visualize 1,000 2D points.

Usage examples:
    python examples/plot_1000_points.py
    python examples/plot_1000_points.py --method poisson --min-distance 0.025 --count 1000
    python examples/plot_1000_points.py --count 500 --seed 7 --no-show --save-plot out.png
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

# Allow running directly via `python examples/plot_1000_points.py` from repo root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.data import PointSet
from engine.generation import (
    generate_grid_points,
    generate_poisson_disk_points,
    generate_uniform_points,
)
from engine.visualization import plot_point_set


def parse_args() -> argparse.Namespace:
    """Parse command-line parameters for point generation and plotting."""
    parser = argparse.ArgumentParser(
        description="Generate, save/load, and visualize 2D points with PointArt Engine."
    )
    parser.add_argument(
        "--method",
        choices=("grid", "uniform", "poisson"),
        default="grid",
        help="Sampling method to use (default: grid).",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=3600,
        help="Number of points for grid/uniform or max_points for poisson (default: 3600, 45x80 on 16:9).",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=8.0,
        help="Dot marker size for plotting (default: 8.0).",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Optional explicit row count when --method grid is used.",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=None,
        help="Optional explicit column count when --method grid is used.",
    )
    parser.add_argument(
        "--min-distance",
        type=float,
        default=0.025,
        help="Minimum separation for poisson sampling (default: 0.025).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible generation (default: 42).",
    )
    parser.add_argument(
        "--bounds",
        type=float,
        nargs=4,
        default=(0.0, 0.0, 16.0, 9.0),
        metavar=("MIN_X", "MIN_Y", "MAX_X", "MAX_Y"),
        help="Artboard bounding box (default: 0 0 16 9 widescreen).",
    )
    parser.add_argument(
        "--show-axes",
        action="store_true",
        help="Show X/Y axis ticks and gridlines instead of a clean dot canvas.",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="Optional path to save the generated PointSet JSON.",
    )
    parser.add_argument(
        "--save-plot",
        type=Path,
        default=None,
        help="Optional path to save the rendered PNG plot.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Skip opening an interactive Matplotlib window.",
    )
    return parser.parse_args()


def main() -> None:
    """Generate points, verify JSON save/load round-trip, and plot them."""
    args = parse_args()

    bounds = tuple(args.bounds)

    if args.method == "grid":
        generated = generate_grid_points(
            count=args.count,
            bounds=bounds,
            rows=args.rows,
            cols=args.cols,
        )
    elif args.method == "uniform":
        generated = generate_uniform_points(count=args.count, bounds=bounds, seed=args.seed)
    else:
        generated = generate_poisson_disk_points(
            min_distance=args.min_distance,
            bounds=bounds,
            max_points=args.count,
            seed=args.seed,
        )

    if args.save_json is not None:
        json_path = generated.save_json(args.save_json)
        loaded = PointSet.load_json(json_path)
        print(f"Saved and reloaded {len(loaded)} points from {json_path}")
    else:
        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_json = Path(tmp_dir) / "points.json"
            generated.save_json(temp_json)
            loaded = PointSet.load_json(temp_json)
            print(f"Generated, saved, and reloaded {len(loaded)} points (method={args.method})")

    plot_point_set(
        loaded,
        point_size=args.point_size,
        clean=not args.show_axes,
        save_path=args.save_plot,
        show=not args.no_show,
    )
    if args.save_plot is not None:
        print(f"Saved plot to {args.save_plot}")


if __name__ == "__main__":
    main()
