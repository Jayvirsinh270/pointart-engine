"""Headless smoke tests for the PySide6 desktop UI and layer separation."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtWidgets import QApplication, QGraphicsScene

from app.canvas import build_canvas_layers
from app.main_window import MainWindow
from engine.pipeline import (
    PipelineConfig,
    run_combined_pipeline,
    run_image_mesh_pipeline,
    run_outline_pipeline,
    run_point_pipeline,
    run_prompt_pipeline,
)


def _get_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_canvas_layers_build_and_toggle_visibility() -> None:
    """build_canvas_layers creates 4 toggleable groups from a PipelineResult."""
    _get_qapp()
    result = run_point_pipeline(PipelineConfig(point_count=60, seed=42))
    scene = QGraphicsScene()
    layers = build_canvas_layers(scene, result)

    assert layers.points_group.isVisible()
    assert layers.edges_group.isVisible()
    assert layers.clusters_group.isVisible()
    assert layers.boundaries_group.isVisible()

    layers.set_visibility(
        show_points=False,
        show_edges=True,
        show_clusters=False,
        show_boundaries=True,
    )
    assert not layers.points_group.isVisible()
    assert layers.edges_group.isVisible()
    assert not layers.clusters_group.isVisible()
    assert layers.boundaries_group.isVisible()


def test_main_window_initializes_and_applies_pipeline_result() -> None:
    """MainWindow defaults to clean grid points-only view and updates summary."""
    _get_qapp()
    window = MainWindow()
    try:
        assert window._sampling_combo.currentText() == "grid"
        assert window._count_spin.value() == 3600
        assert window._show_points_cb.isChecked()
        assert not window._show_edges_cb.isChecked()
        assert not window._show_clusters_cb.isChecked()
        assert not window._show_boundaries_cb.isChecked()

        result = run_point_pipeline(PipelineConfig(point_count=50, seed=7))
        window._on_pipeline_finished(result)
        summary = window._summary_label.text()
        assert "Points:" in summary
        assert "Clusters:" in summary
        assert "Shapes:" in summary

        prompt_result = run_prompt_pipeline("bird", PipelineConfig(point_count=200))
        window._on_pipeline_finished(prompt_result)
        assert "Shapes: 5" in window._summary_label.text()
    finally:
        window._thread_pool.waitForDone(2000)
        window.close()


def test_main_window_point_mesh_and_drag_edit(tmp_path: Path) -> None:
    """MainWindow renders PointMesh and updates vertex/triangles on drag."""
    _get_qapp()
    img = np.full((80, 120, 3), 210, dtype=np.uint8)
    img[:, :60] = (200, 50, 50)
    img_path = tmp_path / "mesh_input.png"
    Image.fromarray(img).save(img_path)

    window = MainWindow()
    try:
        mesh_res = run_image_mesh_pipeline(img_path, PipelineConfig(point_count=500, seed=1))
        window._on_pipeline_finished(mesh_res)
        assert "Mesh Triangles:" in window._summary_label.text()
        assert window._layers is not None
        assert len(window._layers.triangle_items) == mesh_res.point_mesh.triangle_count

        orig_pts = mesh_res.point_set.points.copy()
        cx, cy = float(orig_pts[10, 0]), float(orig_pts[10, 1])

        window._on_drag_started()
        window._warp_radius_spin.setValue(30.0)
        window._on_warp_dragged(cx, cy, 5.0, 3.0)
        assert not np.allclose(window._current_result.point_set.points, orig_pts)

        window._on_undo_edit()
        assert np.allclose(window._current_result.point_set.points, orig_pts)

        window._on_drag_started()
        window._on_warp_dragged(cx, cy, -4.0, 2.0)
        window._on_reset_edits()
        assert np.allclose(window._current_result.point_set.points, orig_pts)
    finally:
        window._thread_pool.waitForDone(2000)
        window.close()


def test_main_window_outline_doc_warp_and_undo(tmp_path: Path) -> None:
    """MainWindow renders OutlineDocument and supports warp + Undo + Reset."""
    _get_qapp()
    img = np.full((140, 180, 3), 240, dtype=np.uint8)
    img[30:110, 50:130] = (45, 30, 25)
    img_path = tmp_path / "char.png"
    Image.fromarray(img).save(img_path)

    window = MainWindow()
    try:
        out_res = run_outline_pipeline(img_path, PipelineConfig(seed=1))
        window._on_pipeline_finished(out_res)
        assert "Outline Paths:" in window._summary_label.text()
        assert window._layers is not None
        assert len(window._layers.outline_items) == len(out_res.outline_doc.paths)

        orig_pts = out_res.point_set.points.copy()
        cx, cy = float(orig_pts[0, 0]), float(orig_pts[0, 1])

        window._on_drag_started(cx, cy)
        window._warp_radius_spin.setValue(25.0)
        window._on_warp_dragged(cx, cy, 6.0, -4.0)
        assert not np.allclose(window._current_result.point_set.points, orig_pts)

        window._on_undo_edit()
        assert np.allclose(window._current_result.point_set.points, orig_pts)

        window._on_redo_edit()
        assert not np.allclose(window._current_result.point_set.points, orig_pts)

        window._on_undo_edit()
        assert np.allclose(window._current_result.point_set.points, orig_pts)

        prev_dots = len(window._current_result.point_set)
        window._on_dot_add(float(orig_pts[0, 0]) + 1.0, float(orig_pts[0, 1]) + 1.0)
        assert len(window._current_result.point_set) >= prev_dots

        prev_path_count = len(window._current_result.outline_doc.paths)
        window._on_stroke_drawn([(10.0, 10.0), (20.0, 25.0), (35.0, 30.0)])
        assert len(window._current_result.outline_doc.paths) == prev_path_count + 1
    finally:
        window._thread_pool.waitForDone(2000)
        window.close()


def test_combined_mode_outline_edit_preserves_shading_and_mesh(tmp_path: Path) -> None:
    """Editing outlines in Combined mode must keep point_mesh and smooth_shading_image."""
    _get_qapp()
    img = np.full((120, 160, 3), 235, dtype=np.uint8)
    img[25:95, 45:115] = (40, 80, 180)
    img_path = tmp_path / "combined.png"
    Image.fromarray(img).save(img_path)

    window = MainWindow()
    try:
        res = run_combined_pipeline(img_path, PipelineConfig(point_count=500, seed=3))
        assert res.point_mesh is not None
        assert res.smooth_shading_image is not None
        assert res.outline_doc is not None
        window._on_pipeline_finished(res)

        pts = res.point_set.points
        if len(pts) > 0:
            window._on_drag_started(float(pts[0, 0]), float(pts[0, 1]))
            window._on_warp_dragged(float(pts[0, 0]), float(pts[0, 1]), 5.0, -3.0)
            assert window._current_result.point_mesh is not None
            assert window._current_result.smooth_shading_image is not None
            window._on_undo_edit()
            assert window._current_result.point_mesh is not None
            assert window._current_result.smooth_shading_image is not None
    finally:
        window._thread_pool.waitForDone(2000)
        window.close()


def test_engine_does_not_import_pyside6() -> None:
    """Core engine package must remain strictly independent of PySide6."""
    import engine  # noqa: F401

    engine_modules = [
        name for name in sys.modules if name == "engine" or name.startswith("engine.")
    ]
    assert len(engine_modules) > 0
    for mod_name in engine_modules:
        mod = sys.modules[mod_name]
        if mod is not None and hasattr(mod, "__dict__"):
            for val in mod.__dict__.values():
                mod_of_val = getattr(val, "__module__", "")
                assert not str(mod_of_val).startswith("PySide6")
