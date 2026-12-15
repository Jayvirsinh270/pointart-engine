"""Unit tests for 2D Matplotlib point, cluster, and boundary visualization."""

from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from engine.data import PointSet  # noqa: E402
from engine.generation import generate_uniform_points  # noqa: E402
from engine.geometry import extract_concave_hull_boundary  # noqa: E402
from engine.spatial import cluster_points_dbscan, find_k_nearest_neighbors  # noqa: E402
from engine.visualization import plot_boundaries, plot_clusters, plot_point_set  # noqa: E402


def test_plot_1000_points_and_save_png(tmp_path: Path) -> None:
    """plot_point_set renders 1,000 points and writes a PNG file when save_path is set."""
    point_set = generate_uniform_points(count=1000, seed=42)
    out_png = tmp_path / "points_1000.png"

    fig = plot_point_set(point_set, save_path=out_png, show=False)
    try:
        assert out_png.exists()
        assert out_png.stat().st_size > 0
        assert "1000 points" in fig.axes[0].get_title()
    finally:
        plt.close(fig)


def test_plot_empty_point_set() -> None:
    """Plotting an empty PointSet succeeds without error."""
    empty = PointSet(points=np.empty((0, 2), dtype=np.float64))
    fig = plot_point_set(empty, title="Empty", show=False)
    try:
        assert fig.axes[0].get_title() == "Empty"
    finally:
        plt.close(fig)


def test_plot_clean_mode_and_invalid_figsize() -> None:
    """clean=True hides axis ticks and spines; invalid figsize raises ValueError."""
    ps = generate_uniform_points(count=10, bounds=(0.0, 0.0, 16.0, 9.0), seed=1)
    fig = plot_point_set(ps, clean=True, figsize=(12.0, 6.75), show=False)
    try:
        ax = fig.axes[0]
        assert list(ax.get_xticks()) == []
        assert list(ax.get_yticks()) == []
        assert not ax.spines["top"].get_visible()
    finally:
        plt.close(fig)

    with pytest.raises(ValueError, match="figsize"):
        plot_point_set(ps, figsize=(0.0, 5.0), show=False)


def test_plot_point_set_validates_inputs() -> None:
    """Invalid point_set type or non-positive point_size raises an error."""
    with pytest.raises(TypeError, match="PointSet"):
        plot_point_set([[0.0, 0.0]], show=False)  # type: ignore[arg-type]

    ps = generate_uniform_points(count=5, seed=1)
    with pytest.raises(ValueError, match="point_size"):
        plot_point_set(ps, point_size=0.0, show=False)


def test_plot_connections_can_be_shown_and_hidden() -> None:
    """show_connections=True adds a LineCollection; show_connections=False omits it."""
    square = PointSet(points=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    graph = find_k_nearest_neighbors(square, k=2)

    fig_shown = plot_point_set(square, connections=graph, show_connections=True, show=False)
    fig_hidden = plot_point_set(square, connections=graph, show_connections=False, show=False)
    try:
        # LineCollection is stored in ax.collections alongside the PathCollection for scatter.
        assert len(fig_shown.axes[0].collections) == 2
        assert len(fig_hidden.axes[0].collections) == 1
    finally:
        plt.close(fig_shown)
        plt.close(fig_hidden)


def test_plot_clusters_renders_clusters_and_noise(tmp_path: Path) -> None:
    """plot_clusters renders clusters and noise into a PNG without errors."""
    pts = PointSet(
        points=[
            [0.0, 0.0],
            [0.1, 0.0],
            [0.0, 0.1],
            [5.0, 5.0],
        ]
    )
    res = cluster_points_dbscan(pts, eps=0.3, min_samples=2)
    out_png = tmp_path / "clusters.png"

    fig = plot_clusters(res, clean=True, save_path=out_png, show=False)
    try:
        assert out_png.exists()
        assert out_png.stat().st_size > 0
        assert "Clusters: 1" in fig.axes[0].get_title()
        assert "Noise: 1" in fig.axes[0].get_title()
    finally:
        plt.close(fig)


def test_plot_boundaries_over_points(tmp_path: Path) -> None:
    """plot_boundaries renders extracted Shape outlines over source points."""
    ps = generate_uniform_points(count=40, bounds=(0.0, 0.0, 4.0, 4.0), seed=5)
    boundary_res = extract_concave_hull_boundary(ps, ratio=0.4)
    out_png = tmp_path / "boundaries.png"

    fig = plot_boundaries(
        boundary_res.shapes,
        point_set=ps,
        clean=True,
        save_path=out_png,
        show=False,
    )
    try:
        assert out_png.exists()
        assert out_png.stat().st_size > 0
        assert "1 shape" in fig.axes[0].get_title()
    finally:
        plt.close(fig)
