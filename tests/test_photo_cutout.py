"""Unit and pipeline tests for border-seeded CIELAB + GrabCut photo cutout."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from ai.cutout import check_smart_cutout_availability, predict_smart_foreground_mask
from app.main_window import MainWindow
from engine.export import FABRICATION_LAYER_COLORS, export_fabrication_svg
from engine.image import PhotoCutoutResult, extract_photo_cutout, render_laser_preview
from engine.pipeline import PipelineConfig, run_photo_cutout_pipeline

SVG_NS = "{http://www.w3.org/2000/svg}"


def _build_gradient_sky_with_black_white_subject(w: int = 320, h: int = 200) -> np.ndarray:
    """Create a blue-to-white gradient sky with a subject containing BOTH black and white."""
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    r = np.clip(70 + 140 * ys, 0, 255)
    g = np.clip(165 + 75 * ys, 0, 255)
    b = np.clip(215 + 35 * ys, 0, 255)
    img = np.stack(
        (
            np.broadcast_to(r, (h, w)),
            np.broadcast_to(g, (h, w)),
            np.broadcast_to(b, (h, w)),
        ),
        axis=-1,
    ).astype(np.uint8)

    # Subject touching bottom border with white body + black head/ears
    cv2.ellipse(img, (160, 165), (48, 55), 0, 0, 360, (250, 248, 244), -1)
    cv2.circle(img, (160, 100), 34, (20, 20, 24), -1)
    cv2.circle(img, (134, 74), 12, (20, 20, 24), -1)
    cv2.circle(img, (186, 74), 12, (20, 20, 24), -1)
    # Bright eyes inside black head (creates nested holes in ENGRAVE layer)
    cv2.circle(img, (148, 98), 6, (245, 220, 160), -1)
    cv2.circle(img, (172, 98), 6, (245, 220, 160), -1)
    return img


def test_extract_photo_cutout_separates_bw_subject_from_gradient_sky(tmp_path: Path) -> None:
    """Cutout separates both black & white parts from a blue gradient background."""
    img = _build_gradient_sky_with_black_white_subject()
    res = extract_photo_cutout(img, include_engrave_details=True)

    assert isinstance(res, PhotoCutoutResult)
    assert len(res.cut_shapes) == 1
    assert len(res.engrave_shapes) >= 1
    assert res.preview_rgba.shape == (200, 320, 4)

    # Subject bounds should stay centered, NOT span the whole 320px sky width
    min_x, _, max_x, _ = res.cut_shapes[0].bounds
    assert min_x > 80.0
    assert max_x < 240.0

    svg_path = tmp_path / "cutout.svg"
    export_fabrication_svg(res.all_layers, svg_path, target_width_mm=80.0, calibration_square_mm=10.0)
    root = ET.parse(svg_path).getroot()
    groups = {g.attrib["id"]: g for g in root.findall(f"{SVG_NS}g")}
    assert "CUT" in groups
    assert "ENGRAVE" in groups
    assert "CALIBRATION" in groups
    assert groups["CUT"].find(f"{SVG_NS}path").attrib["stroke"] == FABRICATION_LAYER_COLORS["CUT"]
    assert groups["ENGRAVE"].find(f"{SVG_NS}path").attrib["fill"] == FABRICATION_LAYER_COLORS["ENGRAVE"]


def test_extract_photo_cutout_blank_image_and_validation() -> None:
    """Blank uniform background returns warning cleanly; bad thresholds raise ValueError."""
    blank = np.full((80, 100, 3), (120, 180, 220), dtype=np.uint8)
    res = extract_photo_cutout(blank)
    assert res.cut_shapes == []
    assert any("No foreground subject" in w for w in res.warnings)

    with pytest.raises(ValueError, match="Thresholds"):
        extract_photo_cutout(blank, bg_threshold=30.0, fg_threshold=20.0)


def test_photo_cutout_pipeline_and_ui_integration(tmp_path: Path) -> None:
    """Pipeline and MainWindow render cutout preview + summary and show ready layers."""
    img = _build_gradient_sky_with_black_white_subject()
    img_path = tmp_path / "subject.png"
    Image.fromarray(img).save(img_path)

    result = run_photo_cutout_pipeline(img_path, PipelineConfig(use_smart_cutout=False))
    assert "CUT" in result.cutout_layers
    assert result.cutout_preview_image is not None
    assert result.laser_preview_image is not None
    assert result.cutout_backend == "cielab_plane_grabcut"

    app = QApplication.instance() or QApplication([])
    assert app is not None
    window = MainWindow()
    try:
        window._on_pipeline_finished(result)
        summary = window._summary_label.text()
        assert "Ready to export:" in summary
        assert "Cut" in summary
        assert "Backend:" in summary
        assert window._advanced_toggle.isChecked() is False

        # Switching to Laser Preview must rebuild cleanly without losing layers
        laser_idx = window._preview_mode_combo.findData("laser")
        assert laser_idx >= 0
        window._preview_mode_combo.setCurrentIndex(laser_idx)
        assert window._current_result.laser_preview_image is not None
    finally:
        window._thread_pool.waitForDone(2000)
        window.close()


def test_outer_connected_fill_preserves_interior_choker_and_laser_preview() -> None:
    """Trapped interior black regions (choker/eyes) must stay solid inside CUT mask."""
    # Construct a white subject on black bg with a black interior bar (choker)
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[20:119, 30:90] = 255
    mask[65:75, 42:78] = 0  # interior dark hole simulating a black choker
    img = np.stack((mask, mask, mask), axis=-1)

    res = extract_photo_cutout(
        img,
        mask_override=mask,
        fill_interior=True,
        include_engrave_details=True,
        backend_name="mock_mask",
    )
    assert res.metadata["method"] == "mock_mask"
    # Interior choker hole must be filled solid in CUT mask (no holes in CUT perimeter)
    assert len(res.cut_shapes) == 1
    assert len(res.cut_shapes[0].polygons()[0].interiors) == 0

    laser = render_laser_preview(res)
    assert laser.shape == (120, 120, 3)
    # Top-left corner is blank white sheet
    assert tuple(int(c) for c in laser[0, 0]) == (248, 248, 245)


def test_smart_cutout_availability_and_model_validation() -> None:
    """Availability check works lazily; invalid model name raises ValueError."""
    avail = check_smart_cutout_availability()
    assert isinstance(avail.is_available, bool)
    dummy = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Unsupported cutout model"):
        predict_smart_foreground_mask(dummy, model_name="not-a-model")
