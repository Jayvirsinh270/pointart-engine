"""Density-based clustering for 2D point sets."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import DBSCAN

from engine.data.point_set import PointSet

NOISE_LABEL = -1


@dataclass(frozen=True)
class ClusterResult:
    """Immutable result of clustering a PointSet without mutating the source data.

    Attributes:
        point_set: Original ``PointSet`` (preserved unmodified).
        labels: Read-only 1D int64 array of cluster IDs (``-1`` indicates noise).
        metadata: Dictionary describing the clustering algorithm and parameters.
    """

    point_set: PointSet
    labels: NDArray[np.int64]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.point_set, PointSet):
            raise TypeError(
                f"point_set must be a PointSet, got {type(self.point_set).__name__}."
            )

        labels_arr = np.asarray(self.labels, dtype=np.int64)
        expected_len = len(self.point_set)
        if labels_arr.ndim != 1 or labels_arr.shape[0] != expected_len:
            raise ValueError(
                f"labels must be 1D with length {expected_len}, got shape {labels_arr.shape}."
            )

        labels_copy = labels_arr.copy()
        labels_copy.flags.writeable = False

        object.__setattr__(self, "labels", labels_copy)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def cluster_count(self) -> int:
        """Return the number of distinct clusters (excluding noise label -1)."""
        if self.labels.size == 0:
            return 0
        unique_labels = np.unique(self.labels)
        return int(np.sum(unique_labels != NOISE_LABEL))

    @property
    def noise_count(self) -> int:
        """Return the number of points classified as noise (-1)."""
        return int(np.sum(self.labels == NOISE_LABEL))

    def to_labeled_point_set(self) -> PointSet:
        """Return a derived PointSet with ``cluster_id`` added to attributes."""
        derived_attributes = dict(self.point_set.attributes)
        derived_attributes["cluster_id"] = self.labels
        derived_metadata = dict(self.point_set.metadata)
        derived_metadata["clustering"] = dict(self.metadata)

        return PointSet(
            points=self.point_set.points,
            point_ids=self.point_set.point_ids,
            coordinate_system=self.point_set.coordinate_system,
            attributes=derived_attributes,
            metadata=derived_metadata,
        )


def cluster_points_dbscan(
    point_set: PointSet,
    eps: float = 0.5,
    min_samples: int = 5,
) -> ClusterResult:
    """Cluster a PointSet using DBSCAN without deleting or modifying original points.

    Args:
        point_set: Input ``PointSet``.
        eps: Maximum distance between two points to be considered neighbors (> 0).
        min_samples: Minimum number of points required to form a dense core (>= 1).

    Returns:
        A ``ClusterResult`` containing per-point cluster labels (``-1`` for noise).
    """
    if not isinstance(point_set, PointSet):
        raise TypeError(f"Expected a PointSet instance, got {type(point_set).__name__}.")
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError(f"eps must be a positive finite number, got {eps!r}.")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 1:
        raise ValueError(f"min_samples must be an integer >= 1, got {min_samples!r}.")

    metadata = {
        "method": "dbscan",
        "eps": float(eps),
        "min_samples": min_samples,
    }

    if point_set.is_empty:
        return ClusterResult(
            point_set=point_set,
            labels=np.empty(0, dtype=np.int64),
            metadata=metadata,
        )

    model = DBSCAN(eps=float(eps), min_samples=min_samples)
    labels = model.fit_predict(point_set.points).astype(np.int64, copy=False)

    return ClusterResult(
        point_set=point_set,
        labels=labels,
        metadata=metadata,
    )
