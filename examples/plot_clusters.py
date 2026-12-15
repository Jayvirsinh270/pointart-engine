"""Phase 3 demo: DBSCAN clustering on separated point groups with noise.

Usage examples:
    python examples/plot_clusters.py
    python examples/plot_clusters.py --eps 0.4 --min-samples 5
    python examples/plot_clusters.py --eps 1.2 --min-samples 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.data import PointSet
from engine.spatial import cluster_points_dbscan
from engine.visualization import plot_clusters


def build_demo_point_set(seed: int = 42) -> PointSet:
    """Create 3 separated dense point groups plus scattered noise points."""
    rng = np.random.default_rng(seed)

    group_a = rng.normal(loc=(3.0, 6.0), scale=0.45, size=(120, 2))
    group_b = rng.normal(loc=(8.0, 4.5), scale=0.55, size=(140, 2))
    group_c = rng.normal(loc=(13.0, 6.2), scale=0.40, size=(100, 2))

    noise_x = rng.uniform(0.5, 15.5, size=35)
    noise_y = rng.uniform(0.5, 8.5, size=35)
    noise = np.column_stack((noise_x, noise_y))

    all_points = np.vstack((group_a, group_b, group_c, noise))
    return PointSet(
        points=all_points,
        metadata={"method": "demo_clusters_with_noise", "seed": seed},
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line parameters for DBSCAN clustering demo."""
    parser = argparse.ArgumentParser(
        description="Run DBSCAN clustering and visualize clusters + noise."
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=0.65,
        help="DBSCAN neighborhood radius (default: 0.65).",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=5,
        help="DBSCAN minimum samples per core point (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the synthetic test dataset (default: 42).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Skip opening an interactive Matplotlib window.",
    )
    return parser.parse_args()


def main() -> None:
    """Generate test clusters + noise, run DBSCAN, and plot the result."""
    args = parse_args()
    point_set = build_demo_point_set(seed=args.seed)
    result = cluster_points_dbscan(
        point_set,
        eps=args.eps,
        min_samples=args.min_samples,
    )

    print(
        f"Total points: {len(point_set)} | "
        f"Clusters: {result.cluster_count} | "
        f"Noise: {result.noise_count} | "
        f"eps={args.eps}, min_samples={args.min_samples}"
    )

    plot_clusters(
        result,
        clean=True,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
