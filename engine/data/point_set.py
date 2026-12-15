"""PointSet data model for PointArt Engine.

Coordinate convention:
    By default, PointSet uses ``cartesian_2d`` coordinates where +X points right
    and +Y points upward. Image-space inputs (origin at top-left, +Y downward)
    must be explicitly converted or tagged with ``coordinate_system="image_2d"``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

DEFAULT_COORDINATE_SYSTEM = "cartesian_2d"


def _validate_points_array(points: ArrayLike) -> NDArray[np.float64]:
    """Convert input to a read-only, finite N x 2 float64 NumPy array."""
    try:
        arr = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Points must be convertible to a numeric float64 array.") from exc

    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(
            f"Points array must have shape (N, 2), got shape {arr.shape}."
        )

    if not np.isfinite(arr).all():
        raise ValueError("Points array must contain only finite coordinate values.")

    immutable = arr.copy()
    immutable.flags.writeable = False
    return immutable


def _validate_point_ids(
    point_ids: ArrayLike | None,
    expected_count: int,
) -> NDArray[np.int64]:
    """Validate or generate 1D unique integer point IDs of length expected_count."""
    if point_ids is None:
        ids = np.arange(expected_count, dtype=np.int64)
        ids.flags.writeable = False
        return ids

    try:
        ids = np.asarray(point_ids)
    except (TypeError, ValueError) as exc:
        raise ValueError("point_ids must be convertible to an integer array.") from exc

    if ids.ndim != 1 or ids.shape[0] != expected_count:
        raise ValueError(
            f"point_ids must be 1D with length {expected_count}, got shape {ids.shape}."
        )

    if expected_count == 0:
        empty_ids = np.empty(0, dtype=np.int64)
        empty_ids.flags.writeable = False
        return empty_ids

    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError(f"point_ids must have an integer dtype, got {ids.dtype}.")

    ids_int64 = ids.astype(np.int64, copy=True)
    if np.unique(ids_int64).shape[0] != expected_count:
        raise ValueError("point_ids must contain unique values.")

    ids_int64.flags.writeable = False
    return ids_int64


def _validate_attributes(
    attributes: dict[str, ArrayLike] | None,
    expected_count: int,
) -> dict[str, NDArray[Any]]:
    """Validate per-point attribute arrays against the point count."""
    if not attributes:
        return {}

    validated: dict[str, NDArray[Any]] = {}
    for key, values in attributes.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Attribute names must be non-empty strings.")
        arr = np.asarray(values)
        if arr.ndim != 1 or arr.shape[0] != expected_count:
            raise ValueError(
                f"Attribute '{key}' must be 1D with length {expected_count}, "
                f"got shape {arr.shape}."
            )
        attr_copy = arr.copy()
        attr_copy.flags.writeable = False
        validated[key] = attr_copy
    return validated


@dataclass(frozen=True)
class PointSet:
    """Immutable container for 2D point coordinates and associated metadata.

    Attributes:
        points: Read-only NumPy array of shape (N, 2) with dtype float64.
        point_ids: Read-only 1D int64 array of unique stable point IDs.
        coordinate_system: Coordinate convention identifier (default ``cartesian_2d``).
        attributes: Optional per-point 1D arrays (e.g. ``label``, ``region_id``).
        metadata: Optional dictionary of generation or processing parameters.
    """

    points: NDArray[np.float64]
    point_ids: NDArray[np.int64] | None = None
    coordinate_system: str = DEFAULT_COORDINATE_SYSTEM
    attributes: dict[str, NDArray[Any]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validated_points = _validate_points_array(self.points)
        count = validated_points.shape[0]
        validated_ids = _validate_point_ids(self.point_ids, count)
        validated_attrs = _validate_attributes(self.attributes, count)

        if not isinstance(self.coordinate_system, str) or not self.coordinate_system.strip():
            raise ValueError("coordinate_system must be a non-empty string.")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dictionary.")

        object.__setattr__(self, "points", validated_points)
        object.__setattr__(self, "point_ids", validated_ids)
        object.__setattr__(self, "attributes", validated_attrs)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def __len__(self) -> int:
        return int(self.points.shape[0])

    @property
    def is_empty(self) -> bool:
        """Return True when the PointSet contains zero points."""
        return len(self) == 0

    @property
    def bounds(self) -> tuple[float, float, float, float] | None:
        """Return (min_x, min_y, max_x, max_y), or None if empty."""
        if self.is_empty:
            return None
        mins = np.min(self.points, axis=0)
        maxs = np.max(self.points, axis=0)
        return (float(mins[0]), float(mins[1]), float(maxs[0]), float(maxs[1]))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the PointSet into a JSON-compatible dictionary."""
        return {
            "coordinate_system": self.coordinate_system,
            "points": self.points.tolist(),
            "point_ids": self.point_ids.tolist() if self.point_ids is not None else [],
            "attributes": {
                key: values.tolist() for key, values in self.attributes.items()
            },
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PointSet:
        """Construct a PointSet from a dictionary created by ``to_dict``."""
        if not isinstance(data, dict):
            raise ValueError("Serialized PointSet data must be a JSON object.")
        if "points" not in data:
            raise ValueError("Serialized PointSet data is missing required 'points' key.")

        raw_points = data["points"]
        if raw_points == []:
            points_array: ArrayLike = np.empty((0, 2), dtype=np.float64)
        else:
            points_array = raw_points

        return cls(
            points=points_array,
            point_ids=data.get("point_ids"),
            coordinate_system=data.get("coordinate_system", DEFAULT_COORDINATE_SYSTEM),
            attributes=data.get("attributes", {}),
            metadata=data.get("metadata", {}),
        )

    def save_json(self, path: str | Path) -> Path:
        """Save the PointSet to a human-readable JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> PointSet:
        """Load a PointSet from a JSON file."""
        source = Path(path)
        with source.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return cls.from_dict(data)
