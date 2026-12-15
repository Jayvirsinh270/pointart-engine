"""2D Matplotlib plotting utilities for PointSet inspection."""

from __future__ import annotations

from pathlib import Path

from typing import Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Polygon as MplPolygon

from engine.data.point_set import PointSet
from engine.data.shape import Shape
from engine.spatial.clustering import NOISE_LABEL, ClusterResult
from engine.spatial.neighbors import NeighborGraph


def plot_point_set(
    point_set: PointSet,
    *,
    connections: NeighborGraph | None = None,
    show_connections: bool = True,
    connection_color: str = "#666666",
    connection_alpha: float = 0.45,
    connection_linewidth: float = 0.8,
    title: str | None = None,
    point_size: float = 14.0,
    color: str = "#1f77b4",
    show_bounds: bool = True,
    clean: bool = False,
    figsize: tuple[float, float] = (12.0, 6.75),
    save_path: str | Path | None = None,
    show: bool = True,
) -> Figure:
    """Render a 2D scatter plot of a PointSet and optional neighbor connections.

    Args:
        point_set: The ``PointSet`` to visualize.
        connections: Optional ``NeighborGraph`` of candidate edges to overlay.
        show_connections: Toggle visibility of ``connections`` without recomputing them.
        connection_color: Line color for neighbor connections.
        connection_alpha: Line opacity (0 to 1) for neighbor connections.
        connection_linewidth: Line width for neighbor connections.
        title: Optional plot title. Defaults to a summary of point count and method.
        point_size: Marker area in points^2 (must be > 0).
        color: Matplotlib-compatible marker color.
        show_bounds: Whether to draw a subtle dashed bounding box around the points.
        clean: When True, hide axis ticks, labels, and gridlines for a pure canvas view.
        figsize: Figure dimensions ``(width, height)`` in inches.
        save_path: Optional file path to save the rendered figure (e.g. PNG).
        show: Whether to call ``plt.show()`` to display the plot window.

    Returns:
        The created Matplotlib ``Figure``.
    """
    if not isinstance(point_set, PointSet):
        raise TypeError(f"Expected a PointSet instance, got {type(point_set).__name__}.")
    if connections is not None and not isinstance(connections, NeighborGraph):
        raise TypeError(
            f"Expected connections to be a NeighborGraph, got {type(connections).__name__}."
        )
    if point_size <= 0:
        raise ValueError(f"point_size must be positive, got {point_size}.")
    if len(figsize) != 2 or figsize[0] <= 0 or figsize[1] <= 0:
        raise ValueError(f"figsize must be two positive numbers, got {figsize!r}.")

    fig, ax = plt.subplots(figsize=figsize, dpi=120)

    if (
        connections is not None
        and show_connections
        and connections.edge_count > 0
        and not point_set.is_empty
    ):
        pts = connections.point_set.points
        segments = pts[connections.edges]
        line_collection = LineCollection(
            segments,
            colors=connection_color,
            linewidths=connection_linewidth,
            alpha=connection_alpha,
            zorder=1,
        )
        ax.add_collection(line_collection)

    if not point_set.is_empty:
        ax.scatter(
            point_set.points[:, 0],
            point_set.points[:, 1],
            s=point_size,
            c=color,
            alpha=0.9,
            edgecolors="none",
            zorder=2,
        )
        if show_bounds and point_set.bounds is not None:
            min_x, min_y, max_x, max_y = point_set.bounds
            ax.plot(
                [min_x, max_x, max_x, min_x, min_x],
                [min_y, min_y, max_y, max_y, min_y],
                linestyle="--",
                linewidth=0.8,
                color="#888888",
                alpha=0.6,
            )

    if title is None:
        method = point_set.metadata.get("method", "custom")
        title = f"PointSet ({len(point_set)} points, method={method})"

    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")

    if clean:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    else:
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)

    fig.tight_layout()

    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)

    if show:
        plt.show()

    return fig


def plot_clusters(
    cluster_result: ClusterResult,
    *,
    title: str | None = None,
    point_size: float = 20.0,
    clean: bool = False,
    figsize: tuple[float, float] = (12.0, 6.75),
    save_path: str | Path | None = None,
    show: bool = True,
) -> Figure:
    """Visualize DBSCAN cluster assignments and noise points without hiding noise.

    Args:
        cluster_result: A ``ClusterResult`` from clustering.
        title: Optional plot title. Defaults to a summary of clusters and noise.
        point_size: Marker area in points^2 (must be > 0).
        clean: When True, hide axis ticks, labels, and spines.
        figsize: Figure dimensions ``(width, height)`` in inches.
        save_path: Optional file path to save the rendered figure (e.g. PNG).
        show: Whether to call ``plt.show()`` to display the plot window.

    Returns:
        The created Matplotlib ``Figure``.
    """
    if not isinstance(cluster_result, ClusterResult):
        raise TypeError(
            f"Expected a ClusterResult instance, got {type(cluster_result).__name__}."
        )
    if point_size <= 0:
        raise ValueError(f"point_size must be positive, got {point_size}.")
    if len(figsize) != 2 or figsize[0] <= 0 or figsize[1] <= 0:
        raise ValueError(f"figsize must be two positive numbers, got {figsize!r}.")

    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    points = cluster_result.point_set.points
    labels = cluster_result.labels

    if not cluster_result.point_set.is_empty:
        unique_clusters = sorted(
            int(lbl) for lbl in np.unique(labels) if lbl != NOISE_LABEL
        )
        cmap = plt.get_cmap("tab10" if len(unique_clusters) <= 10 else "tab20")

        for idx, cluster_id in enumerate(unique_clusters):
            mask = labels == cluster_id
            color = cmap(idx % cmap.N)
            ax.scatter(
                points[mask, 0],
                points[mask, 1],
                s=point_size,
                color=color,
                label=f"Cluster {cluster_id} ({int(np.sum(mask))})",
                alpha=0.9,
                edgecolors="none",
            )

        noise_mask = labels == NOISE_LABEL
        if np.any(noise_mask):
            ax.scatter(
                points[noise_mask, 0],
                points[noise_mask, 1],
                s=point_size * 1.1,
                color="#7f7f7f",
                marker="x",
                label=f"Noise ({int(np.sum(noise_mask))})",
                alpha=0.85,
            )

        ax.legend(loc="upper right", frameon=True, fontsize=8)

    if title is None:
        eps = cluster_result.metadata.get("eps", "?")
        min_samples = cluster_result.metadata.get("min_samples", "?")
        title = (
            f"DBSCAN Clusters: {cluster_result.cluster_count} | "
            f"Noise: {cluster_result.noise_count} "
            f"(eps={eps}, min_samples={min_samples})"
        )

    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")

    if clean:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    else:
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)

    fig.tight_layout()

    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)

    if show:
        plt.show()

    return fig


def plot_boundaries(
    shapes: Sequence[Shape],
    *,
    point_set: PointSet | None = None,
    title: str | None = None,
    point_size: float = 14.0,
    fill_alpha: float = 0.18,
    edge_width: float = 2.0,
    clean: bool = False,
    figsize: tuple[float, float] = (12.0, 6.75),
    save_path: str | Path | None = None,
    show: bool = True,
) -> Figure:
    """Display extracted Shape boundaries overlaid on optional source points.

    Args:
        shapes: Sequence of ``Shape`` objects to draw.
        point_set: Optional ``PointSet`` to plot underneath the boundaries.
        title: Optional plot title.
        point_size: Marker area in points^2 for ``point_set``.
        fill_alpha: Fill opacity for polygon interiors (0 for outline only).
        edge_width: Line width for boundary outlines.
        clean: When True, hide axis ticks, labels, and spines.
        figsize: Figure dimensions ``(width, height)`` in inches.
        save_path: Optional file path to save the rendered figure (e.g. PNG).
        show: Whether to call ``plt.show()`` to display the plot window.

    Returns:
        The created Matplotlib ``Figure``.
    """
    if point_set is not None and not isinstance(point_set, PointSet):
        raise TypeError(
            f"Expected point_set to be a PointSet or None, got {type(point_set).__name__}."
        )
    if point_size <= 0:
        raise ValueError(f"point_size must be positive, got {point_size}.")
    if len(figsize) != 2 or figsize[0] <= 0 or figsize[1] <= 0:
        raise ValueError(f"figsize must be two positive numbers, got {figsize!r}.")

    fig, ax = plt.subplots(figsize=figsize, dpi=120)

    if point_set is not None and not point_set.is_empty:
        ax.scatter(
            point_set.points[:, 0],
            point_set.points[:, 1],
            s=point_size,
            color="#4a6fa5",
            alpha=0.65,
            edgecolors="none",
            zorder=1,
        )

    cmap = plt.get_cmap("tab10")
    for idx, shape in enumerate(shapes):
        if not isinstance(shape, Shape):
            raise TypeError(f"Expected Shape instances, got {type(shape).__name__}.")
        color = cmap(idx % cmap.N)
        for poly in shape.polygons():
            ext_coords = np.asarray(poly.exterior.coords, dtype=np.float64)
            patch = MplPolygon(
                ext_coords,
                closed=True,
                facecolor=color,
                edgecolor="none",
                alpha=fill_alpha,
                zorder=2,
            )
            ax.add_patch(patch)
            ax.plot(
                ext_coords[:, 0],
                ext_coords[:, 1],
                color=color,
                linewidth=edge_width,
                zorder=3,
            )
            for interior in poly.interiors:
                hole_coords = np.asarray(interior.coords, dtype=np.float64)
                ax.plot(
                    hole_coords[:, 0],
                    hole_coords[:, 1],
                    color=color,
                    linewidth=edge_width * 0.85,
                    linestyle="--",
                    zorder=3,
                )

    if title is None:
        title = f"Extracted Boundaries ({len(shapes)} shape{'s' if len(shapes) != 1 else ''})"

    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")

    if clean:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    else:
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)

    fig.tight_layout()

    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)

    if show:
        plt.show()

    return fig
