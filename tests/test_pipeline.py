"""Unit tests for the end-to-end GUI-independent geometry pipeline."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from engine.pipeline import (
    PipelineConfig,
    PipelineResult,
    run_combined_pipeline,
    run_image_mesh_pipeline,
    run_outline_pipeline,
    run_point_pipeline,
    run_sketch_pipeline,
)


def test_run_point_pipeline_poisson_end_to_end() -> None:
    """Point pipeline runs sampling -> neighbors -> clusters -> boundaries -> cleanup."""
    config = PipelineConfig(
        sampling_method="poisson",
        point_count=120,
        bounds=(0.0, 0.0, 8.0, 6.0),
        poisson_min_distance=0.45,
        neighbor_k=4,
        dbscan_eps=0.85,
        dbscan_min_samples=4,
        hull_ratio=0.3,
        simplify_tolerance=0.05,
        smooth_iterations=1,
        seed=42,
    )
    res = run_point_pipeline(config)

    assert isinstance(res, PipelineResult)
    assert len(res.point_set) > 20
    assert res.neighbor_graph.edge_count > 0
    assert res.cluster_result.cluster_count >= 1
    assert len(res.raw_shapes) >= 1
    assert len(res.cleaned_shapes) == len(res.raw_shapes)
    assert all(shape.is_valid for shape in res.cleaned_shapes)


def test_run_point_pipeline_invalid_sampling_method() -> None:
    """Unsupported sampling_method raises ValueError."""
    with pytest.raises(ValueError, match="Unsupported sampling_method"):
        run_point_pipeline(PipelineConfig(sampling_method="hex_unknown"))


def test_run_sketch_pipeline_end_to_end(tmp_path: Path) -> None:
    """Sketch pipeline loads an image and extracts valid cleaned Shapes."""
    canvas = np.full((200, 300, 3), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (40, 40), (140, 150), (10, 10, 10), thickness=-1)
    cv2.circle(canvas, (220, 100), 35, (10, 10, 10), thickness=-1)

    img_path = tmp_path / "sketch.png"
    Image.fromarray(canvas).save(img_path)

    res = run_sketch_pipeline(img_path, PipelineConfig(simplify_tolerance=1.0, smooth_iterations=1))
    assert len(res.point_sets if hasattr(res, "point_sets") else res.point_set) > 0
    assert len(res.raw_shapes) == 2
    assert len(res.cleaned_shapes) == 2
    assert all(shape.is_valid for shape in res.cleaned_shapes)


def test_run_image_mesh_pipeline_end_to_end(tmp_path: Path) -> None:
    """Image mesh pipeline creates a full-color PointMesh and mesh edge graph."""
    canvas = np.full((120, 180, 3), 240, dtype=np.uint8)
    cv2.rectangle(canvas, (30, 30), (150, 90), (20, 120, 220), thickness=-1)
    img_path = tmp_path / "color.png"
    Image.fromarray(canvas).save(img_path)

    res = run_image_mesh_pipeline(img_path, PipelineConfig(point_count=500, seed=42))
    assert res.point_mesh is not None
    assert res.point_mesh.triangle_count > 500
    assert res.neighbor_graph.edge_count > 500


def test_run_outline_pipeline_end_to_end(tmp_path: Path) -> None:
    """Outline pipeline extracts editable dot-connected paths from a 2D image."""
    canvas = np.full((180, 220, 3), 240, dtype=np.uint8)
    cv2.circle(canvas, (110, 90), 45, (35, 35, 45), thickness=-1)
    cv2.circle(canvas, (110, 95), 32, (240, 200, 175), thickness=-1)
    img_path = tmp_path / "character.png"
    Image.fromarray(canvas).save(img_path)

    res = run_outline_pipeline(img_path, PipelineConfig(seed=42))
    assert res.outline_doc is not None
    assert len(res.outline_doc.paths) >= 2
    assert len(res.point_set) == res.outline_doc.total_dots


def test_run_combined_pipeline_end_to_end(tmp_path: Path) -> None:
    """Combined pipeline produces both smooth Gouraud shading and Bezier outlines."""
    canvas = np.full((140, 200, 3), 235, dtype=np.uint8)
    cv2.rectangle(canvas, (40, 30), (160, 110), (35, 95, 195), thickness=-1)
    img_path = tmp_path / "combined.png"
    Image.fromarray(canvas).save(img_path)

    res = run_combined_pipeline(img_path, PipelineConfig(point_count=500, seed=42))
    assert res.point_mesh is not None
    assert res.smooth_shading_image is not None
    assert res.outline_doc is not None
