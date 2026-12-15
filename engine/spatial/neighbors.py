"""Spatial indexing and neighbor-relationship queries using SciPy cKDTree."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from engine.data.point_set import PointSet


@dataclass(frozen=True)
class NeighborGraph:
    """Immutable container of candidate undirected neighbor edges for a PointSet.

    Edges are stored as unique index pairs ``(i, j)`` with ``i < j`` so that
    self-connections and duplicate bidirectional pairs are never included.

    Attributes:
        point_set: The source ``PointSet`` (unmodified).
        edges: Read-only ``(M, 2)`` int64 array of point index pairs ``(i, j)``.
        distances: Read-only ``(M,)`` float64 array of Euclidean edge lengths.
        metadata: Dictionary describing the query method and parameters.
    """

    point_set: PointSet
    edges: NDArray[np.int64]
    distances: NDArray[np.float64]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.point_set, PointSet):
            raise TypeError(
                f"point_set must be a PointSet, got {type(self.point_set).__name__}."
            )

        edges_arr = np.asarray(self.edges, dtype=np.int64)
        if edges_arr.ndim != 2 or edges_arr.shape[1] != 2:
            raise ValueError(f"edges must have shape (M, 2), got {edges_arr.shape}.")

        dist_arr = np.asarray(self.distances, dtype=np.float64)
        if dist_arr.ndim != 1 or dist_arr.shape[0] != edges_arr.shape[0]:
            raise ValueError(
                f"distances must be 1D with length {edges_arr.shape[0]}, "
                f"got shape {dist_arr.shape}."
            )

        edges_copy = edges_arr.copy()
        edges_copy.flags.writeable = False
        dist_copy = dist_arr.copy()
        dist_copy.flags.writeable = False

        object.__setattr__(self, "edges", edges_copy)
        object.__setattr__(self, "distances", dist_copy)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def __len__(self) -> int:
        return int(self.edges.shape[0])

    @property
    def edge_count(self) -> int:
        """Return the number of unique undirected candidate edges."""
        return len(self)


def _compute_edge_distances(
    points: NDArray[np.float64],
    edges: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Compute Euclidean distances for an (M, 2) edge index array."""
    if edges.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    deltas = points[edges[:, 1]] - points[edges[:, 0]]
    return np.hypot(deltas[:, 0], deltas[:, 1]).astype(np.float64)


def _deduplicate_undirected_edges(
    pairs: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Remove self-loops and normalize undirected pairs so i < j without duplicates."""
    if pairs.shape[0] == 0:
        return np.empty((0, 2), dtype=np.int64)

    non_self = pairs[pairs[:, 0] != pairs[:, 1]]
    if non_self.shape[0] == 0:
        return np.empty((0, 2), dtype=np.int64)

    ordered = np.sort(non_self, axis=1)
    unique_edges = np.unique(ordered, axis=0)
    return unique_edges.astype(np.int64, copy=False)


def find_k_nearest_neighbors(
    point_set: PointSet,
    k: int = 4,
) -> NeighborGraph:
    """Find up to ``k`` nearest neighbors for each point using ``cKDTree``.

    Self-connections are excluded and reciprocal pairs ``(i, j)`` / ``(j, i)``
    are deduplicated into a single undirected edge with ``i < j``.

    Args:
        point_set: Input ``PointSet``.
        k: Number of nearest neighbors to query per point (must be >= 1).

    Returns:
        A ``NeighborGraph`` containing unique candidate edges and distances.
    """
    if not isinstance(point_set, PointSet):
        raise TypeError(f"Expected a PointSet instance, got {type(point_set).__name__}.")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}.")

    metadata = {"method": "knn", "k": k}
    point_count = len(point_set)
    if point_count < 2:
        return NeighborGraph(
            point_set=point_set,
            edges=np.empty((0, 2), dtype=np.int64),
            distances=np.empty(0, dtype=np.float64),
            metadata=metadata,
        )

    effective_k = min(k, point_count - 1)
    tree = cKDTree(point_set.points)
    _, indices = tree.query(point_set.points, k=effective_k + 1)

    # First column is always the point itself (distance 0) when points are distinct;
    # still filter explicitly with _deduplicate_undirected_edges for duplicate coordinates.
    src_indices = np.repeat(np.arange(point_count, dtype=np.int64), effective_k)
    dst_indices = indices[:, 1:].reshape(-1).astype(np.int64)
    raw_pairs = np.column_stack((src_indices, dst_indices))

    edges = _deduplicate_undirected_edges(raw_pairs)
    distances = _compute_edge_distances(point_set.points, edges)

    return NeighborGraph(
        point_set=point_set,
        edges=edges,
        distances=distances,
        metadata=metadata,
    )


def find_radius_neighbors(
    point_set: PointSet,
    radius: float,
) -> NeighborGraph:
    """Find all unique point pairs within Euclidean ``radius`` using ``cKDTree``.

    Args:
        point_set: Input ``PointSet``.
        radius: Search radius (must be > 0 and finite).

    Returns:
        A ``NeighborGraph`` containing unique candidate edges with ``i < j``.
    """
    if not isinstance(point_set, PointSet):
        raise TypeError(f"Expected a PointSet instance, got {type(point_set).__name__}.")
    if (
        isinstance(radius, bool)
        or not isinstance(radius, (int, float))
        or not math.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError(f"radius must be a positive finite number, got {radius!r}.")

    metadata = {"method": "radius", "radius": float(radius)}
    if len(point_set) < 2:
        return NeighborGraph(
            point_set=point_set,
            edges=np.empty((0, 2), dtype=np.int64),
            distances=np.empty(0, dtype=np.float64),
            metadata=metadata,
        )

    tree = cKDTree(point_set.points)
    pairs = tree.query_pairs(r=float(radius), output_type="ndarray")
    edges = _deduplicate_undirected_edges(pairs.astype(np.int64, copy=False))
    distances = _compute_edge_distances(point_set.points, edges)

    return NeighborGraph(
        point_set=point_set,
        edges=edges,
        distances=distances,
        metadata=metadata,
    )
