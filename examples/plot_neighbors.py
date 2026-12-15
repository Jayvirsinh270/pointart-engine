"""Phase 2 demo: find and visualize nearest-neighbor connections on 2D points.

Usage examples:
    python examples/plot_neighbors.py
    python examples/plot_neighbors.py --query radius --radius 0.45
    python examples/plot_neighbors.py --sampling poisson --min-distance 0.35 --k 4
    python examples/plot_neighbors.py --hide-connections --no-show
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.generation import (
    generate_grid_points,
    generate_poisson_disk_points,
    generate_uniform_points,
)
from engine.spatial import find_k_nearest_neighbors, find_radius_neighbors
from engine.visualization import plot_point_set


def parse_args() -> argparse.Namespace:
    """Parse command-line options for neighbor-graph generation and plotting."""
    parser = argparse.ArgumentParser(
        description="Compute and visualize cKDTree neighbor connections."
    )
    parser.add_argument(
        "--sampling",
        choices=("grid", "poisson", "uniform"),
        default="grid",
        help="Point sampling strategy (default: grid).",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=400,
        help="Point count for grid/uniform or max_points for poisson (default: 400).",
    )
    parser.add_argument(
        "--min-distance",
        type=float,
        default=0.45,
        help="Minimum separation when --sampling poisson is used (default: 0.45).",
    )
    parser.add_argument(
        "--query",
        choices=("knn", "radius"),
        default="knn",
        help="Neighbor query mode (default: knn).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=4,
        help="Number of nearest neighbors for --query knn (default: 4).",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=0.75,
        help="Search radius for --query radius (default: 0.75).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for uniform/poisson sampling (default: 42).",
    )
    parser.add_argument(
        "--hide-connections",
        action="store_true",
        help="Hide neighbor connection lines while keeping the point plot.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Skip opening an interactive Matplotlib window.",
    )
    return parser.parse_args()


def main() -> None:
    """Generate points, compute neighbor connections, and display the result."""
    args = parse_args()
    bounds = (0.0, 0.0, 16.0, 9.0)

    if args.sampling == "grid":
        points = generate_grid_points(count=args.count, bounds=bounds)
    elif args.sampling == "poisson":
        points = generate_poisson_disk_points(
            min_distance=args.min_distance,
            bounds=bounds,
            max_points=args.count,
            seed=args.seed,
        )
    else:
        points = generate_uniform_points(count=args.count, bounds=bounds, seed=args.seed)

    if args.query == "knn":
        graph = find_k_nearest_neighbors(points, k=args.k)
        query_label = f"k={args.k}"
    else:
        graph = find_radius_neighbors(points, radius=args.radius)
        query_label = f"radius={args.radius}"

    print(
        f"Points: {len(points)} ({args.sampling}) | "
        f"Unique edges: {graph.edge_count} ({args.query}, {query_label})"
    )

    plot_point_set(
        points,
        connections=graph,
        show_connections=not args.hide_connections,
        title=f"PointArt Neighbors ({len(points)} pts, {graph.edge_count} edges, {query_label})",
        point_size=16.0,
        clean=True,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
