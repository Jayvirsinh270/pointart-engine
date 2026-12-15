"""2D point generation and sampling algorithms for PointArt Engine."""

from __future__ import annotations

import math

import numpy as np

from engine.data.point_set import DEFAULT_COORDINATE_SYSTEM, PointSet

DEFAULT_BOUNDS: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)


def _validate_bounds(
    bounds: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Validate (min_x, min_y, max_x, max_y) bounding box."""
    if len(bounds) != 4:
        raise ValueError(
            f"bounds must be a 4-tuple (min_x, min_y, max_x, max_y), got {bounds!r}."
        )
    min_x, min_y, max_x, max_y = (float(v) for v in bounds)
    if not all(math.isfinite(v) for v in (min_x, min_y, max_x, max_y)):
        raise ValueError("bounds values must all be finite numbers.")
    if max_x <= min_x or max_y <= min_y:
        raise ValueError(
            f"bounds must have max_x > min_x and max_y > min_y, got {bounds!r}."
        )
    return (min_x, min_y, max_x, max_y)


def _resolve_grid_dimensions(
    count: int | None,
    rows: int | None,
    cols: int | None,
    width: float,
    height: float,
) -> tuple[int, int]:
    """Determine (rows, cols) for a structured 2D grid."""
    if rows is not None or cols is not None:
        if rows is None or cols is None:
            raise ValueError("Both rows and cols must be provided together.")
        if (
            isinstance(rows, bool)
            or isinstance(cols, bool)
            or not isinstance(rows, int)
            or not isinstance(cols, int)
            or rows < 0
            or cols < 0
        ):
            raise ValueError(
                f"rows and cols must be non-negative integers, got rows={rows!r}, cols={cols!r}."
            )
        return rows, cols

    target_count = 1000 if count is None else count
    if isinstance(target_count, bool) or not isinstance(target_count, int) or target_count < 0:
        raise ValueError(f"count must be a non-negative integer, got {target_count!r}.")

    if target_count == 0:
        return 0, 0

    target_ratio = height / width
    best_rows = 1
    best_cols = target_count
    best_diff = float("inf")

    limit = int(math.isqrt(target_count))
    for factor in range(1, limit + 1):
        if target_count % factor == 0:
            other = target_count // factor
            for r_cand, c_cand in ((factor, other), (other, factor)):
                diff = abs((r_cand / c_cand) - target_ratio)
                if diff < best_diff:
                    best_diff = diff
                    best_rows = r_cand
                    best_cols = c_cand

    return best_rows, best_cols


def generate_grid_points(
    count: int | None = 1000,
    bounds: tuple[float, float, float, float] = DEFAULT_BOUNDS,
    *,
    rows: int | None = None,
    cols: int | None = None,
) -> PointSet:
    """Generate a structured 2D rectangular grid of evenly spaced points.

    Provide either ``count`` (automatically factored into a clean ``rows x cols``
    grid matching the bounding-box aspect ratio) or explicit ``rows`` and ``cols``.

    Args:
        count: Total number of points when ``rows`` and ``cols`` are omitted.
        bounds: Bounding box as ``(min_x, min_y, max_x, max_y)``.
        rows: Optional explicit number of grid rows.
        cols: Optional explicit number of grid columns.

    Returns:
        A ``PointSet`` containing the structured grid points and metadata.
    """
    min_x, min_y, max_x, max_y = _validate_bounds(bounds)
    grid_rows, grid_cols = _resolve_grid_dimensions(
        count=count,
        rows=rows,
        cols=cols,
        width=max_x - min_x,
        height=max_y - min_y,
    )

    total_points = grid_rows * grid_cols
    metadata = {
        "method": "grid",
        "rows": grid_rows,
        "cols": grid_cols,
        "count": total_points,
        "bounds": [min_x, min_y, max_x, max_y],
    }

    if total_points == 0:
        return PointSet(
            points=np.empty((0, 2), dtype=np.float64),
            coordinate_system=DEFAULT_COORDINATE_SYSTEM,
            metadata=metadata,
        )

    if grid_cols == 1:
        xs = np.array([(min_x + max_x) / 2.0], dtype=np.float64)
    else:
        xs = np.linspace(min_x, max_x, grid_cols, dtype=np.float64)

    if grid_rows == 1:
        ys = np.array([(min_y + max_y) / 2.0], dtype=np.float64)
    else:
        ys = np.linspace(min_y, max_y, grid_rows, dtype=np.float64)

    grid_x, grid_y = np.meshgrid(xs, ys)
    coords = np.column_stack((grid_x.ravel(), grid_y.ravel()))

    return PointSet(
        points=coords,
        coordinate_system=DEFAULT_COORDINATE_SYSTEM,
        metadata=metadata,
    )


def generate_uniform_points(
    count: int = 1000,
    bounds: tuple[float, float, float, float] = DEFAULT_BOUNDS,
    seed: int | None = None,
) -> PointSet:
    """Generate uniformly distributed 2D points within a bounding box.

    Args:
        count: Number of points to generate (must be >= 0).
        bounds: Bounding box as ``(min_x, min_y, max_x, max_y)``.
        seed: Optional random seed for reproducible output.

    Returns:
        A ``PointSet`` containing the generated points and generation metadata.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"count must be a non-negative integer, got {count!r}.")

    min_x, min_y, max_x, max_y = _validate_bounds(bounds)
    metadata = {
        "method": "uniform",
        "count": count,
        "bounds": [min_x, min_y, max_x, max_y],
        "seed": seed,
    }

    if count == 0:
        return PointSet(
            points=np.empty((0, 2), dtype=np.float64),
            coordinate_system=DEFAULT_COORDINATE_SYSTEM,
            metadata=metadata,
        )

    rng = np.random.default_rng(seed)
    xs = rng.uniform(min_x, max_x, size=count)
    ys = rng.uniform(min_y, max_y, size=count)
    coords = np.column_stack((xs, ys))

    return PointSet(
        points=coords,
        coordinate_system=DEFAULT_COORDINATE_SYSTEM,
        metadata=metadata,
    )


def generate_poisson_disk_points(
    min_distance: float,
    bounds: tuple[float, float, float, float] = DEFAULT_BOUNDS,
    max_points: int | None = None,
    k_candidates: int = 30,
    seed: int | None = None,
) -> PointSet:
    """Generate evenly spaced 2D points using Bridson's Poisson-disk sampling.

    Every pair of generated points is separated by at least ``min_distance``.

    Args:
        min_distance: Minimum Euclidean distance between any two points (> 0).
        bounds: Bounding box as ``(min_x, min_y, max_x, max_y)``.
        max_points: Optional upper limit on the number of generated points.
        k_candidates: Candidate attempts per active point before deactivation.
        seed: Optional random seed for reproducible output.

    Returns:
        A ``PointSet`` containing the sampled points and generation metadata.
    """
    if (
        isinstance(min_distance, bool)
        or not isinstance(min_distance, (int, float))
        or not math.isfinite(min_distance)
        or min_distance <= 0
    ):
        raise ValueError(f"min_distance must be a positive finite number, got {min_distance!r}.")

    if max_points is not None:
        if isinstance(max_points, bool) or not isinstance(max_points, int) or max_points < 0:
            raise ValueError(
                f"max_points must be a non-negative integer or None, got {max_points!r}."
            )

    if isinstance(k_candidates, bool) or not isinstance(k_candidates, int) or k_candidates <= 0:
        raise ValueError(f"k_candidates must be a positive integer, got {k_candidates!r}.")

    min_x, min_y, max_x, max_y = _validate_bounds(bounds)
    metadata = {
        "method": "poisson_disk",
        "min_distance": float(min_distance),
        "max_points": max_points,
        "k_candidates": k_candidates,
        "bounds": [min_x, min_y, max_x, max_y],
        "seed": seed,
    }

    if max_points == 0:
        return PointSet(
            points=np.empty((0, 2), dtype=np.float64),
            coordinate_system=DEFAULT_COORDINATE_SYSTEM,
            metadata=metadata,
        )

    width = max_x - min_x
    height = max_y - min_y
    cell_size = float(min_distance) / math.sqrt(2.0)
    grid_cols = max(1, int(math.ceil(width / cell_size)))
    grid_rows = max(1, int(math.ceil(height / cell_size)))
    grid = np.full((grid_rows, grid_cols), -1, dtype=np.int64)

    rng = np.random.default_rng(seed)
    points_list: list[tuple[float, float]] = []
    active_indices: list[int] = []

    def _grid_cell(px: float, py: float) -> tuple[int, int]:
        col = min(grid_cols - 1, max(0, int((px - min_x) / cell_size)))
        row = min(grid_rows - 1, max(0, int((py - min_y) / cell_size)))
        return row, col

    def _is_valid_candidate(px: float, py: float) -> bool:
        if not (min_x <= px <= max_x and min_y <= py <= max_y):
            return False
        row, col = _grid_cell(px, py)
        row_start = max(0, row - 2)
        row_end = min(grid_rows, row + 3)
        col_start = max(0, col - 2)
        col_end = min(grid_cols, col + 3)
        min_dist_sq = min_distance * min_distance

        for r in range(row_start, row_end):
            for c in range(col_start, col_end):
                neighbor_idx = int(grid[r, c])
                if neighbor_idx != -1:
                    nx, ny = points_list[neighbor_idx]
                    dx = px - nx
                    dy = py - ny
                    if dx * dx + dy * dy < min_dist_sq:
                        return False
        return True

    first_x = float(rng.uniform(min_x, max_x))
    first_y = float(rng.uniform(min_y, max_y))
    points_list.append((first_x, first_y))
    active_indices.append(0)
    first_row, first_col = _grid_cell(first_x, first_y)
    grid[first_row, first_col] = 0

    while active_indices:
        if max_points is not None and len(points_list) >= max_points:
            break

        active_pos = int(rng.integers(0, len(active_indices)))
        base_idx = active_indices[active_pos]
        base_x, base_y = points_list[base_idx]
        found = False

        for _ in range(k_candidates):
            angle = float(rng.uniform(0.0, 2.0 * math.pi))
            radius = float(rng.uniform(min_distance, 2.0 * min_distance))
            cand_x = base_x + radius * math.cos(angle)
            cand_y = base_y + radius * math.sin(angle)

            if _is_valid_candidate(cand_x, cand_y):
                new_idx = len(points_list)
                points_list.append((cand_x, cand_y))
                active_indices.append(new_idx)
                c_row, c_col = _grid_cell(cand_x, cand_y)
                grid[c_row, c_col] = new_idx
                found = True
                break

        if not found:
            active_indices.pop(active_pos)

    return PointSet(
        points=np.asarray(points_list, dtype=np.float64),
        coordinate_system=DEFAULT_COORDINATE_SYSTEM,
        metadata=metadata,
    )
