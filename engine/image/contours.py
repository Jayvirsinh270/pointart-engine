"""Convert raster sketch images into foreground masks, PointSets, and Shapes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from engine.data.point_set import PointSet
from engine.data.shape import Shape
from engine.geometry.boundaries import extract_mask_contours
from engine.geometry.smoothing import simplify_shape
from engine.image.preprocessing import (
    extract_foreground_mask,
    load_sketch_image,
    normalize_sketch,
)


@dataclass(frozen=True)
class SketchExtractionResult:
    """Result of converting a raster sketch into vector contours and point sets.

    Attributes:
        point_sets: Contour vertex ``PointSet`` objects in ``cartesian_2d`` coordinates.
        shapes: Validated ``Shape`` objects extracted from the sketch mask.
        mask: Intermediate 2D uint8 foreground mask (0 or 255).
        warnings: Diagnostic messages for blank masks or disconnected/invalid contours.
        metadata: Extraction parameters and image dimensions.
    """

    point_sets: list[PointSet] = field(default_factory=list)
    shapes: list[Shape] = field(default_factory=list)
    mask: NDArray[np.uint8] = field(
        default_factory=lambda: np.empty((0, 0), dtype=np.uint8)
    )
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def sketch_to_contours(
    image_or_path: str | Path | ArrayLike,
    *,
    max_dimension: int = 800,
    blur_kernel: int = 5,
    method: str = "otsu",
    dark_foreground: bool = True,
    threshold: int = 128,
    min_area: float = 25.0,
    simplify_tolerance: float | None = None,
) -> SketchExtractionResult:
    """Extract foreground contours as PointSets and Shapes from a sketch image.

    Args:
        image_or_path: File path to a sketch image, or an image array.
        max_dimension: Resize proportionally if longest side exceeds this value.
        blur_kernel: Odd Gaussian blur kernel size (0 or 1 disables blurring).
        method: Mask extraction method (``"otsu"``, ``"fixed"``, or ``"canny"``).
        dark_foreground: True for dark ink on light paper; False for light on dark.
        threshold: Pixel threshold when ``method="fixed"``.
        min_area: Minimum contour area in pixels^2 to keep.
        simplify_tolerance: Optional RDP simplification tolerance applied to Shapes.

    Returns:
        A ``SketchExtractionResult`` containing extracted ``PointSet``s, ``Shape``s,
        the intermediate binary mask, and any warnings.
    """
    if isinstance(image_or_path, (str, Path)):
        raw_image = load_sketch_image(image_or_path)
    else:
        raw_image = np.asarray(image_or_path)

    gray = normalize_sketch(
        raw_image,
        max_dimension=max_dimension,
        blur_kernel=blur_kernel,
    )
    mask = extract_foreground_mask(
        gray,
        method=method,
        dark_foreground=dark_foreground,
        threshold=threshold,
    )

    boundary_res = extract_mask_contours(mask, min_area=min_area, flip_y=True)

    shapes: list[Shape] = []
    point_sets: list[PointSet] = []
    for shape in boundary_res.shapes:
        processed = (
            simplify_shape(shape, tolerance=simplify_tolerance)
            if simplify_tolerance is not None
            else shape
        )
        shapes.append(processed)
        if processed.boundary_points is not None:
            point_sets.append(processed.boundary_points)

    metadata = {
        "method": method,
        "max_dimension": max_dimension,
        "dark_foreground": dark_foreground,
        "min_area": float(min_area),
        "simplify_tolerance": simplify_tolerance,
        "normalized_shape": [int(gray.shape[0]), int(gray.shape[1])],
    }

    return SketchExtractionResult(
        point_sets=point_sets,
        shapes=shapes,
        mask=mask,
        warnings=list(boundary_res.warnings),
        metadata=metadata,
    )
