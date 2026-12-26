"""Unit tests for full-frame wallpaper detection and Wood Plaque halftone mode."""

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

from app.main_window import MainWindow
from engine.export import export_fabrication_svg
from engine.image import WoodPlaqueResult, extract_photo_cutout, generate_wood_plaque
from engine.pipeline import run_plaque_pipeline

SVG_NS = "{http://www.w3.org/2000/svg}"


def test_full_frame_wallpaper_detection_warning() -> None:
    """When foreground covers almost the entire frame, emit a full-frame tip warning."""
    img = np.full((120, 180, 3), 200, dtype=np.uint8)
    full_mask = np.full((120, 180), 255, dtype=np.uint8)

    res = extract_photo_cutout(img, mask_override=full_mask, backend_name="mock")
    assert res.metadata["is_full_frame"] is True
    assert any("Full-frame wallpaper" in w for w in res.warnings)
    assert any("Cut Margin" in w for w in res.warnings)


def test_generate_wood_plaque_creates_native_svg_circles_and_score(tmp_path: Path) -> None:
    """Wood Plaque generates halftone dots, sharp edge SCORE strokes, and compact <circle> SVG."""
    img = np.full((180, 260, 3), 235, dtype=np.uint8)
    # Dark dramatic left half + high-contrast face/circle
    img[:, :120] = (35, 35, 45)
    cv2.circle(img, (185, 90), 42, (20, 20, 25), thickness=4)
    cv2.circle(img, (185, 90), 18, (80, 90, 100), thickness=-1)

    plaque = generate_wood_plaque(img, dot_columns=32, hanging_hole=True)
    assert isinstance(plaque, WoodPlaqueResult)
    assert len(plaque.cut_shapes) == 1
    assert len(plaque.cut_shapes[0].polygons()[0].interiors) == 1  # hanging hole
    assert plaque.metadata["dot_count"] > 50
    assert plaque.preview_rgb.shape == (180, 260, 3)

    svg_path = tmp_path / "plaque.svg"
    export_fabrication_svg(
        plaque.all_layers,
        svg_path,
        target_width_mm=120.0,
        score_strokes=plaque.score_strokes,
        calibration_square_mm=10.0,
    )
    root = ET.parse(svg_path).getroot()
    engrave = root.find(f"{SVG_NS}g[@id='ENGRAVE']")
    assert engrave is not None
    circles = engrave.findall(f"{SVG_NS}circle")
    assert len(circles) == plaque.metadata["dot_count"]

    with pytest.raises(ValueError, match="dot_columns"):
        generate_wood_plaque(img, dot_columns=4)


def test_plaque_pipeline_and_ui_summary(tmp_path: Path) -> None:
    """MainWindow renders Wood Plaque summary and switches cleanly to laser preview."""
    img = np.full((100, 160, 3), 180, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (100, 80), (25, 25, 30), thickness=-1)
    img_path = tmp_path / "wall.png"
    Image.fromarray(img).save(img_path)

    res = run_plaque_pipeline(img_path, dot_columns=24, hanging_hole=False)
    assert res.cutout_backend == "clahe_halftone_plaque"
    assert res.laser_preview_image is not None

    app = QApplication.instance() or QApplication([])
    assert app is not None
    window = MainWindow()
    try:
        window._on_pipeline_finished(res)
        assert "Wood Plaque ready:" in window._summary_label.text()
    finally:
        window._thread_pool.waitForDone(2000)
        window.close()
