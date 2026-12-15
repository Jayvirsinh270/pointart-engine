"""Unit tests for Phase 8 optional AI segmentation, evaluation, and fallback."""

import numpy as np
import pytest

from ai import (
    AdaptiveSketchSegmenter,
    ModelAvailability,
    OtsuBaselineSegmenter,
    TorchDeepLabSegmenter,
    check_torch_availability,
    evaluate_segmenter,
    segment_to_shapes,
)
from ai.evaluation import build_default_evaluation_set, compute_mask_iou


def test_availability_check_returns_dataclass() -> None:
    """check_torch_availability inspects optional ML packages without importing torch."""
    avail = check_torch_availability()
    assert isinstance(avail, ModelAvailability)
    assert isinstance(avail.can_run_torch_segmentation, bool)


def test_adaptive_segmenter_improves_uneven_lighting_over_otsu() -> None:
    """AdaptiveSketchSegmenter outperforms global Otsu on unevenly lit sketches."""
    samples = build_default_evaluation_set()
    uneven = [s for s in samples if s.name == "uneven_lighting"]

    otsu_metrics = evaluate_segmenter(OtsuBaselineSegmenter(), uneven)
    adaptive_metrics = evaluate_segmenter(
        AdaptiveSketchSegmenter(bg_sigma=45.0),
        uneven,
    )

    assert adaptive_metrics.mean_iou > otsu_metrics.mean_iou
    assert adaptive_metrics.mean_iou > 0.70
    assert adaptive_metrics.mean_latency_ms >= 0.0
    assert adaptive_metrics.max_peak_memory_mb >= 0.0


def test_segment_to_shapes_produces_valid_geometry() -> None:
    """SegmentationResult mask converts cleanly into validated Shape objects."""
    samples = build_default_evaluation_set()
    seg = AdaptiveSketchSegmenter(bg_sigma=45.0).segment_foreground(
        samples[0].image
    )
    boundary_res = segment_to_shapes(seg, min_area=50.0)

    assert len(boundary_res.shapes) == 2
    assert all(shape.is_valid for shape in boundary_res.shapes)


def test_torch_segmenter_raises_clear_error_when_missing() -> None:
    """When torch/torchvision are not installed, TorchDeepLabSegmenter fails clearly."""
    avail = check_torch_availability()
    if avail.can_run_torch_segmentation:
        pytest.skip("torch and torchvision are installed in this environment")

    segmenter = TorchDeepLabSegmenter()
    dummy = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(ImportError, match="PyTorch and torchvision are required"):
        segmenter.segment_foreground(dummy)


def test_compute_mask_iou_edge_cases() -> None:
    """IoU handles identical, disjoint, and empty masks cleanly."""
    a = np.array([[255, 0], [0, 0]], dtype=np.uint8)
    b = np.array([[0, 255], [0, 0]], dtype=np.uint8)
    empty = np.zeros((2, 2), dtype=np.uint8)

    assert compute_mask_iou(a, a) == pytest.approx(1.0)
    assert compute_mask_iou(a, b) == pytest.approx(0.0)
    assert compute_mask_iou(empty, empty) == pytest.approx(1.0)
