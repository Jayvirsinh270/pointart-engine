"""Unit tests for pretrained SubjectPriorityDetector and priority-guided PointMesh."""

import cv2
import numpy as np
import pytest

from ai import ImportanceMapResult, SubjectPriorityDetector
from engine.geometry import image_to_point_mesh


def test_subject_priority_detector_boosts_salient_subject() -> None:
    """Detector produces a >= 1.0 priority map with higher weight on foreground subject."""
    img = np.full((180, 260, 3), (225, 225, 230), dtype=np.uint8)
    # Distinct foreground object on the right side
    cv2.circle(img, (195, 90), 38, (210, 65, 45), thickness=-1)
    cv2.circle(img, (182, 82), 6, (25, 25, 25), thickness=-1)
    cv2.circle(img, (208, 82), 6, (25, 25, 25), thickness=-1)

    result = SubjectPriorityDetector().predict(img)
    assert isinstance(result, ImportanceMapResult)
    assert result.priority_map.shape == (180, 260)
    assert float(np.min(result.priority_map)) >= 1.0
    assert result.latency_ms >= 0.0

    bg_mean = float(np.mean(result.priority_map[:, :80]))
    fg_mean = float(np.mean(result.priority_map[55:125, 160:230]))
    assert fg_mean > bg_mean


def test_importance_map_increases_point_density_in_priority_region() -> None:
    """Passing an importance_map focuses more PointMesh vertices in the priority zone."""
    img = np.full((160, 240, 3), 200, dtype=np.uint8)
    # Two identical squares on left and right
    cv2.rectangle(img, (25, 45), (85, 115), (40, 120, 210), thickness=-1)
    cv2.rectangle(img, (155, 45), (215, 115), (40, 120, 210), thickness=-1)

    imp = np.ones((160, 240), dtype=np.float32)
    imp[35:125, 145:225] = 6.0  # Boost right square

    mesh = image_to_point_mesh(img, point_count=600, importance_map=imp, seed=42)
    pts = mesh.point_set.points
    left_pts = int(np.sum(pts[:, 0] < 120.0))
    right_pts = int(np.sum(pts[:, 0] >= 120.0))
    assert right_pts > left_pts * 1.4


def test_subject_priority_validation() -> None:
    """Invalid image dimensions or importance_map raise ValueError."""
    with pytest.raises(ValueError, match="2D grayscale or 3D"):
        SubjectPriorityDetector().predict(np.zeros((10,), dtype=np.uint8))

    img = np.full((40, 40, 3), 120, dtype=np.uint8)
    bad_imp = np.full((40, 40), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        image_to_point_mesh(img, point_count=40, importance_map=bad_imp)
