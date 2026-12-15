"""Unit tests for Phase 6 sketch image loading, masking, and contour extraction."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from engine.image import (
    SketchExtractionResult,
    extract_foreground_mask,
    load_sketch_image,
    normalize_sketch,
    sketch_to_contours,
)


def _make_high_contrast_sketch() -> np.ndarray:
    """Create a white-background RGB image with a dark filled square and circle."""
    img = np.full((240, 320, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (30, 40), (130, 180), (15, 15, 15), thickness=-1)
    cv2.circle(img, (230, 120), 45, (15, 15, 15), thickness=-1)
    return img


def test_load_and_normalize_sketch_preserves_aspect_ratio(tmp_path: Path) -> None:
    """load_sketch_image loads RGB arrays and normalize_sketch resizes proportionally."""
    raw = np.full((600, 1200, 3), 255, dtype=np.uint8)
    img_path = tmp_path / "wide_sketch.png"
    Image.fromarray(raw).save(img_path)

    loaded = load_sketch_image(img_path)
    assert loaded.shape == (600, 1200, 3)
    assert loaded.dtype == np.uint8

    norm = normalize_sketch(loaded, max_dimension=300, blur_kernel=3)
    assert norm.ndim == 2
    assert norm.shape == (150, 300)

    with pytest.raises(FileNotFoundError):
        load_sketch_image(tmp_path / "missing.png")


def test_extract_foreground_mask_methods() -> None:
    """otsu, fixed, and canny methods all detect foreground on a high-contrast sketch."""
    gray = normalize_sketch(_make_high_contrast_sketch(), max_dimension=400, blur_kernel=3)

    for method in ("otsu", "fixed", "canny"):
        mask = extract_foreground_mask(gray, method=method, dark_foreground=True)
        assert mask.shape == gray.shape
        assert mask.dtype == np.uint8
        assert np.any(mask == 255)
        assert np.any(mask == 0)


def test_sketch_to_contours_end_to_end(tmp_path: Path) -> None:
    """High-contrast sketch converts into valid Shapes and cartesian_2d PointSets."""
    sketch = _make_high_contrast_sketch()
    img_path = tmp_path / "sketch.png"
    Image.fromarray(sketch).save(img_path)

    res = sketch_to_contours(
        img_path,
        method="otsu",
        min_area=50.0,
        simplify_tolerance=1.0,
    )
    assert isinstance(res, SketchExtractionResult)
    assert len(res.shapes) == 2
    assert len(res.point_sets) == 2
    assert all(shape.is_valid for shape in res.shapes)
    assert all(ps.coordinate_system == "cartesian_2d" for ps in res.point_sets)


def test_sketch_to_contours_blank_image_and_validation() -> None:
    """Blank white image returns empty shapes with warning; invalid args raise ValueError."""
    blank = np.full((100, 100, 3), 255, dtype=np.uint8)
    res = sketch_to_contours(blank, method="fixed", threshold=128)
    assert res.shapes == []
    assert res.point_sets == []
    assert any("No contours" in w for w in res.warnings)

    with pytest.raises(ValueError, match="odd"):
        normalize_sketch(blank, blur_kernel=4)

    with pytest.raises(ValueError, match="Unsupported mask method"):
        extract_foreground_mask(np.zeros((10, 10), dtype=np.uint8), method="invalid")
