"""Main desktop window for PointArt Engine (PySide6).

All geometry algorithms live in ``engine/`` and run on a background worker thread
so the UI remains responsive.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
    QGraphicsScene,
)

from app.canvas import CanvasLayers, CanvasView, build_canvas_layers
from engine.data import PointSet
from engine.export import (
    export_outlines_to_svg,
    export_point_mesh_to_svg,
    export_shapes_to_svg,
)
from engine.geometry import OutlinePath
from engine.pipeline import (
    PipelineConfig,
    PipelineResult,
    process_point_set,
    run_combined_pipeline,
    run_image_mesh_pipeline,
    run_outline_pipeline,
    run_point_pipeline,
    run_prompt_pipeline,
    run_sketch_pipeline,
)
from engine.procedural import supported_objects


class _WorkerSignals(QObject):
    """Signals emitted by background pipeline tasks."""

    finished = Signal(object)
    failed = Signal(str)


class _PipelineWorker(QRunnable):
    """Execute a pure-Python engine pipeline function off the UI thread."""

    def __init__(self, task: Callable[[], PipelineResult]) -> None:
        super().__init__()
        self._task = task
        self.signals = _WorkerSignals()

    def run(self) -> None:
        try:
            result = self._task()
        except Exception as exc:  # noqa: BLE001 - surface any engine error safely to UI
            self.signals.failed.emit(str(exc))
            return
        self.signals.finished.emit(result)


class MainWindow(QMainWindow):
    """Primary desktop window with interactive canvas, layer toggles, and parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PointArt Engine")
        self.resize(1360, 820)

        self._thread_pool = QThreadPool.globalInstance()
        self._current_result: PipelineResult | None = None
        self._original_mesh = None
        self._original_outline_doc = None
        self._active_outline_idx: int | None = None
        self._undo_stack: list[object] = []
        self._redo_stack: list[object] = []
        self._layers: CanvasLayers | None = None

        self._scene = QGraphicsScene(self)
        self._canvas = CanvasView(self._scene, self)
        self._canvas.drag_started.connect(self._on_drag_started)
        self._canvas.warp_dragged.connect(self._on_warp_dragged)
        self._canvas.stroke_drawn.connect(self._on_stroke_drawn)
        self._canvas.dot_add_requested.connect(self._on_dot_add)
        self._canvas.dot_delete_requested.connect(self._on_dot_delete)
        self._canvas.brush_radius_adjusted.connect(self._warp_radius_spin.setValue) if hasattr(self, "_warp_radius_spin") else None

        undo_shortcut = QShortcut(QKeySequence("Ctrl+Z"), self)
        undo_shortcut.activated.connect(self._on_undo_edit)
        redo_shortcut = QShortcut(QKeySequence("Ctrl+Y"), self)
        redo_shortcut.activated.connect(self._on_redo_edit)
        redo_shortcut_alt = QShortcut(QKeySequence("Ctrl+Shift+Z"), self)
        redo_shortcut_alt.activated.connect(self._on_redo_edit)

        self._build_ui()
        self._canvas.brush_radius_adjusted.connect(self._warp_radius_spin.setValue)
        for key, idx in (("1", 0), ("2", 1), ("3", 2), ("4", 3)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(lambda i=idx: self._tool_combo.setCurrentIndex(i))
        self._run_generated_points_pipeline()

    def _build_ui(self) -> None:
        """Construct the control sidebar, canvas viewport, and status bar."""
        central = QWidget(self)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(10)

        controls_container = QWidget()
        controls_layout = QVBoxLayout(controls_container)
        controls_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        controls_layout.setSpacing(10)

        controls_layout.addWidget(self._create_prompt_group())
        controls_layout.addWidget(self._create_actions_group())
        controls_layout.addWidget(self._create_layers_group())
        controls_layout.addWidget(self._create_parameters_group())
        controls_layout.addWidget(self._create_summary_group())
        controls_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(330)
        scroll.setWidget(controls_container)

        root_layout.addWidget(scroll)
        root_layout.addWidget(self._canvas, stretch=1)
        self.setCentralWidget(central)

        self.statusBar().showMessage("Ready")

    def _create_prompt_group(self) -> QGroupBox:
        """Create the 'What do you want to make?' prompt input and Build button."""
        group = QGroupBox("What do you want to make?")
        layout = QVBoxLayout(group)

        self._prompt_input = QLineEdit()
        self._prompt_input.setPlaceholderText("e.g. house, bird, tree, car, house and tree")
        self._prompt_input.returnPressed.connect(self._on_build_from_prompt)

        self._build_prompt_btn = QPushButton("Build Picture from Dots")
        self._build_prompt_btn.clicked.connect(self._on_build_from_prompt)

        hint = QLabel("Try: " + ", ".join(supported_objects()))
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #555555; font-size: 11px;")

        layout.addWidget(self._prompt_input)
        layout.addWidget(self._build_prompt_btn)
        layout.addWidget(hint)
        return group

    def _create_actions_group(self) -> QGroupBox:
        """Create import, generation, and export action buttons."""
        group = QGroupBox("Actions")
        layout = QVBoxLayout(group)

        self._run_btn = QPushButton("Generate & Run Pipeline")
        self._run_btn.clicked.connect(self._run_generated_points_pipeline)

        self._import_combined_btn = QPushButton("Import 2D Image (Smooth + Bezier Outlines)...")
        self._import_combined_btn.clicked.connect(self._on_import_combined)

        self._import_outlines_btn = QPushButton("Import 2D Image (Vector Outlines)...")
        self._import_outlines_btn.clicked.connect(self._on_import_outlines)

        self._import_mesh_btn = QPushButton("Import 2D Image (Point Mesh)...")
        self._import_mesh_btn.clicked.connect(self._on_import_image_mesh)

        self._import_sketch_btn = QPushButton("Import B&W Sketch...")
        self._import_sketch_btn.clicked.connect(self._on_import_sketch)

        self._load_points_btn = QPushButton("Load PointSet JSON...")
        self._load_points_btn.clicked.connect(self._on_load_points)

        self._save_points_btn = QPushButton("Save PointSet JSON...")
        self._save_points_btn.clicked.connect(self._on_save_points)

        self._export_svg_btn = QPushButton("Export SVG...")
        self._export_svg_btn.clicked.connect(self._on_export_svg)

        self._fit_view_btn = QPushButton("Fit Canvas to View")
        self._fit_view_btn.clicked.connect(self._canvas.fit_contents)

        for btn in (
            self._run_btn,
            self._import_combined_btn,
            self._import_outlines_btn,
            self._import_mesh_btn,
            self._import_sketch_btn,
            self._load_points_btn,
            self._save_points_btn,
            self._export_svg_btn,
            self._fit_view_btn,
        ):
            layout.addWidget(btn)

        return group

    def _create_layers_group(self) -> QGroupBox:
        """Create visibility checkboxes for each intermediate pipeline layer."""
        group = QGroupBox("Visual Layers")
        layout = QVBoxLayout(group)

        self._show_points_cb = QCheckBox("Points")
        self._show_points_cb.setChecked(True)
        self._show_edges_cb = QCheckBox("Neighbor Edges")
        self._show_edges_cb.setChecked(False)
        self._show_clusters_cb = QCheckBox("Clusters & Noise")
        self._show_clusters_cb.setChecked(False)
        self._show_boundaries_cb = QCheckBox("Shape Boundaries")
        self._show_boundaries_cb.setChecked(False)
        self._show_mesh_cb = QCheckBox("Point Mesh (Color)")
        self._show_mesh_cb.setChecked(True)
        self._tool_combo = QComboBox()
        self._tool_combo.addItems(
            [
                "1: Pan / View",
                "2: Move Outline Dots",
                "3: Draw New Hair / Detail",
                "4: Add / Delete Dot (Shift+Click)",
            ]
        )
        self._tool_combo.currentIndexChanged.connect(self._on_tool_changed)

        self._lock_outline_cb = QCheckBox("Lock Edit to Nearest Outline")
        self._lock_outline_cb.setChecked(True)

        self._warp_radius_spin = QDoubleSpinBox()
        self._warp_radius_spin.setRange(0.0, 500.0)
        self._warp_radius_spin.setSingleStep(5.0)
        self._warp_radius_spin.setValue(25.0)
        self._warp_radius_spin.valueChanged.connect(self._canvas.set_brush_radius)

        self._undo_edit_btn = QPushButton("Undo (Ctrl+Z)")
        self._undo_edit_btn.clicked.connect(self._on_undo_edit)

        self._redo_edit_btn = QPushButton("Redo (Ctrl+Y)")
        self._redo_edit_btn.clicked.connect(self._on_redo_edit)

        self._reset_mesh_btn = QPushButton("Reset Image Edits")
        self._reset_mesh_btn.clicked.connect(self._on_reset_edits)

        self._subject_priority_cb = QCheckBox("ML Face/Subject Priority")
        self._subject_priority_cb.setChecked(True)

        for cb in (
            self._show_points_cb,
            self._show_edges_cb,
            self._show_clusters_cb,
            self._show_boundaries_cb,
            self._show_mesh_cb,
        ):
            cb.toggled.connect(self._apply_layer_visibility)
            layout.addWidget(cb)

        tool_row = QHBoxLayout()
        tool_row.addWidget(QLabel("Edit Tool:"))
        tool_row.addWidget(self._tool_combo)
        layout.addLayout(tool_row)
        layout.addWidget(self._lock_outline_cb)

        radius_row = QHBoxLayout()
        radius_row.addWidget(QLabel("Warp Radius:"))
        radius_row.addWidget(self._warp_radius_spin)
        layout.addLayout(radius_row)
        undo_redo_row = QHBoxLayout()
        undo_redo_row.addWidget(self._undo_edit_btn)
        undo_redo_row.addWidget(self._redo_edit_btn)
        layout.addLayout(undo_redo_row)
        layout.addWidget(self._reset_mesh_btn)
        layout.addWidget(self._subject_priority_cb)

        return group

    def _create_parameters_group(self) -> QGroupBox:
        """Create controls for sampling, spatial, clustering, and cleanup parameters."""
        group = QGroupBox("Pipeline Parameters")
        form = QFormLayout(group)

        self._sampling_combo = QComboBox()
        self._sampling_combo.addItems(["grid", "poisson", "uniform"])

        self._count_spin = QSpinBox()
        self._count_spin.setRange(10, 10000)
        self._count_spin.setValue(3600)
        self._count_spin.setSingleStep(100)

        self._seed_spin = QSpinBox()
        self._seed_spin.setRange(0, 999999)
        self._seed_spin.setValue(42)

        self._k_spin = QSpinBox()
        self._k_spin.setRange(1, 20)
        self._k_spin.setValue(4)

        self._eps_spin = QDoubleSpinBox()
        self._eps_spin.setRange(0.05, 50.0)
        self._eps_spin.setSingleStep(0.05)
        self._eps_spin.setValue(0.85)

        self._min_samples_spin = QSpinBox()
        self._min_samples_spin.setRange(1, 50)
        self._min_samples_spin.setValue(4)

        self._ratio_spin = QDoubleSpinBox()
        self._ratio_spin.setRange(0.0, 1.0)
        self._ratio_spin.setSingleStep(0.05)
        self._ratio_spin.setValue(0.30)

        self._simplify_spin = QDoubleSpinBox()
        self._simplify_spin.setRange(0.0, 20.0)
        self._simplify_spin.setSingleStep(0.02)
        self._simplify_spin.setValue(0.08)

        self._smooth_spin = QSpinBox()
        self._smooth_spin.setRange(0, 5)
        self._smooth_spin.setValue(1)

        form.addRow("Sampling:", self._sampling_combo)
        form.addRow("Point Count:", self._count_spin)
        form.addRow("Random Seed:", self._seed_spin)
        form.addRow("Neighbor K:", self._k_spin)
        form.addRow("DBSCAN eps:", self._eps_spin)
        form.addRow("Min Samples:", self._min_samples_spin)
        form.addRow("Hull Ratio:", self._ratio_spin)
        form.addRow("Simplify Tol:", self._simplify_spin)
        form.addRow("Chaikin Passes:", self._smooth_spin)

        return group

    def _create_summary_group(self) -> QGroupBox:
        """Create read-only summary label for inspecting pipeline counts and warnings."""
        group = QGroupBox("Inspection Summary")
        layout = QVBoxLayout(group)
        self._summary_label = QLabel("No pipeline result yet.")
        self._summary_label.setWordWrap(True)
        layout.addWidget(self._summary_label)
        return group

    def _read_config(self) -> PipelineConfig:
        """Read current UI control values into an immutable PipelineConfig."""
        return PipelineConfig(
            sampling_method=self._sampling_combo.currentText(),
            point_count=self._count_spin.value(),
            seed=self._seed_spin.value(),
            neighbor_k=self._k_spin.value(),
            dbscan_eps=self._eps_spin.value(),
            dbscan_min_samples=self._min_samples_spin.value(),
            hull_ratio=self._ratio_spin.value(),
            simplify_tolerance=self._simplify_spin.value(),
            smooth_iterations=self._smooth_spin.value(),
            use_subject_priority=self._subject_priority_cb.isChecked(),
        )

    def _set_busy(self, busy: bool, message: str) -> None:
        """Disable action triggers while background processing is running."""
        for btn in (
            self._build_prompt_btn,
            self._run_btn,
            self._import_combined_btn,
            self._import_outlines_btn,
            self._import_mesh_btn,
            self._import_sketch_btn,
            self._load_points_btn,
            self._save_points_btn,
            self._export_svg_btn,
        ):
            btn.setEnabled(not busy)
        self.statusBar().showMessage(message)

    def _start_worker(self, task: Callable[[], PipelineResult], status_msg: str) -> None:
        """Launch a pipeline task on QThreadPool."""
        self._set_busy(True, status_msg)
        worker = _PipelineWorker(task)
        worker.signals.finished.connect(self._on_pipeline_finished)
        worker.signals.failed.connect(self._on_pipeline_failed)
        self._thread_pool.start(worker)

    def _on_build_from_prompt(self) -> None:
        prompt = self._prompt_input.text().strip()
        if not prompt:
            QMessageBox.information(
                self,
                "Build Picture",
                "Please type what you want to make (e.g. house, bird, tree, car).",
            )
            return
        self._show_edges_cb.setChecked(True)
        self._show_clusters_cb.setChecked(True)
        self._show_boundaries_cb.setChecked(True)
        config = self._read_config()
        self._start_worker(
            lambda: run_prompt_pipeline(prompt, config),
            f"Building '{prompt}' on the dot grid...",
        )

    def _run_generated_points_pipeline(self) -> None:
        config = self._read_config()
        self._start_worker(
            lambda: run_point_pipeline(config),
            "Generating points and running pipeline...",
        )

    def _on_import_combined(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import 2D Image (Smooth Shading + Bezier Outlines)",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp);;All Files (*)",
        )
        if not file_path:
            return
        self._show_mesh_cb.setChecked(True)
        self._show_boundaries_cb.setChecked(True)
        self._show_points_cb.setChecked(False)
        self._show_edges_cb.setChecked(False)
        self._show_clusters_cb.setChecked(False)
        self._warp_radius_spin.setValue(25.0)
        self._tool_combo.setCurrentIndex(1)
        config = self._read_config()
        self._start_worker(
            lambda: run_combined_pipeline(Path(file_path), config),
            f"Building Smooth Shading + Bezier Outlines from {Path(file_path).name}...",
        )

    def _on_import_outlines(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import 2D Image as Editable Vector Outlines",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp);;All Files (*)",
        )
        if not file_path:
            return
        self._show_boundaries_cb.setChecked(True)
        self._show_points_cb.setChecked(True)
        self._show_edges_cb.setChecked(False)
        self._show_clusters_cb.setChecked(False)
        self._show_mesh_cb.setChecked(False)
        self._warp_radius_spin.setValue(25.0)
        self._tool_combo.setCurrentIndex(1)  # Move Outline Dots ready immediately
        config = self._read_config()
        self._start_worker(
            lambda: run_outline_pipeline(Path(file_path), config),
            f"Extracting editable vector outlines from {Path(file_path).name}...",
        )

    def _on_import_image_mesh(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import 2D Image as Point Mesh",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp);;All Files (*)",
        )
        if not file_path:
            return
        self._show_mesh_cb.setChecked(True)
        self._show_points_cb.setChecked(True)
        self._show_edges_cb.setChecked(False)
        self._show_clusters_cb.setChecked(False)
        self._show_boundaries_cb.setChecked(False)
        config = self._read_config()
        self._start_worker(
            lambda: run_image_mesh_pipeline(Path(file_path), config),
            f"Building Point Mesh from {Path(file_path).name}...",
        )

    def _on_import_sketch(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Sketch Image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp);;All Files (*)",
        )
        if not file_path:
            return
        config = self._read_config()
        self._start_worker(
            lambda: run_sketch_pipeline(Path(file_path), config),
            f"Extracting contours from {Path(file_path).name}...",
        )

    def _on_load_points(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load PointSet JSON",
            "",
            "JSON Files (*.json);;All Files (*)",
        )
        if not file_path:
            return
        config = self._read_config()

        def _load_and_process() -> PipelineResult:
            ps = PointSet.load_json(file_path)
            return process_point_set(ps, config)

        self._start_worker(
            _load_and_process,
            f"Loading {Path(file_path).name}...",
        )

    def _on_save_points(self) -> None:
        if self._current_result is None or self._current_result.point_set.is_empty:
            QMessageBox.information(self, "Save PointSet", "No points to save yet.")
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save PointSet JSON",
            "points.json",
            "JSON Files (*.json)",
        )
        if not file_path:
            return
        self._current_result.point_set.save_json(file_path)
        self.statusBar().showMessage(f"Saved PointSet to {file_path}")

    def _on_export_svg(self) -> None:
        if self._current_result is None:
            QMessageBox.information(self, "Export SVG", "No geometry available to export yet.")
            return
        has_outlines = self._current_result.outline_doc is not None
        has_mesh = self._current_result.point_mesh is not None
        has_shapes = bool(self._current_result.cleaned_shapes)
        if not has_outlines and not has_mesh and not has_shapes:
            QMessageBox.information(
                self,
                "Export SVG",
                "No valid outlines, shapes, or point mesh available to export yet.",
            )
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export SVG",
            "pointart_output.svg",
            "SVG Files (*.svg)",
        )
        if not file_path:
            return
        if self._current_result.outline_doc is not None:
            export_outlines_to_svg(self._current_result.outline_doc, file_path)
        elif self._current_result.point_mesh is not None:
            export_point_mesh_to_svg(self._current_result.point_mesh, file_path)
        else:
            export_shapes_to_svg(
                {"shapes": self._current_result.cleaned_shapes},
                file_path,
            )
        self.statusBar().showMessage(f"Exported SVG to {file_path}")

    def _on_tool_changed(self, index: int) -> None:
        modes = ("pan", "warp", "draw", "edit_dots")
        mode = modes[index] if 0 <= index < len(modes) else "pan"
        self._canvas.set_tool_mode(mode)
        if mode == "warp":
            self.statusBar().showMessage(
                "Left-drag: move dots | Ctrl+Wheel: resize brush | Right-drag: pan"
            )
        elif mode == "draw":
            self.statusBar().showMessage(
                "Left-drag: draw new hair/detail stroke | Right-drag: pan"
            )
        elif mode == "edit_dots":
            self.statusBar().showMessage(
                "Left-click: insert dot on outline | Shift+Left-click: delete dot | Right-drag: pan"
            )

    def _push_undo_state(self, state: object) -> None:
        self._undo_stack.append(state)
        if len(self._undo_stack) > 40:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def _on_drag_started(self, start_x: float = 0.0, start_y: float = 0.0) -> None:
        if self._current_result is None:
            return
        if self._current_result.outline_doc is not None:
            self._push_undo_state(self._current_result.outline_doc)
            if self._lock_outline_cb.isChecked():
                self._active_outline_idx = self._current_result.outline_doc.nearest_path_index(
                    start_x, start_y
                )
            else:
                self._active_outline_idx = None
        elif self._current_result.point_mesh is not None:
            self._push_undo_state(self._current_result.point_mesh)

    def _on_warp_dragged(
        self,
        center_x: float,
        center_y: float,
        dx: float,
        dy: float,
    ) -> None:
        if self._current_result is None or self._layers is None:
            return
        if self._current_result.outline_doc is not None:
            target_idx = self._active_outline_idx if self._lock_outline_cb.isChecked() else None
            updated_doc, affected_paths = self._current_result.outline_doc.warp_points(
                center_x,
                center_y,
                dx,
                dy,
                radius=self._warp_radius_spin.value(),
                target_path_index=target_idx,
            )
            self._apply_updated_outlines(updated_doc, affected_paths)
            return
        mesh = self._current_result.point_mesh
        if mesh is None:
            return
        updated_mesh, affected = mesh.warp_points(
            center_x,
            center_y,
            dx,
            dy,
            radius=self._warp_radius_spin.value(),
        )
        self._apply_updated_mesh(updated_mesh, affected)

    def _on_stroke_drawn(self, raw_points: list[tuple[float, float]]) -> None:
        if self._current_result is None or self._current_result.outline_doc is None:
            return
        if len(raw_points) < 2:
            return
        doc = self._current_result.outline_doc
        self._push_undo_state(doc)
        new_path = OutlinePath(
            path_id=f"user_stroke_{len(doc.paths)}",
            point_set=PointSet(points=np.asarray(raw_points, dtype=np.float64)),
            closed=False,
            stroke_color=(25, 25, 30),
            fill_color=None,
            layer="details",
        )
        updated_doc = doc.add_path(new_path)
        self._apply_updated_outlines(updated_doc, affected_paths=None)
        self.statusBar().showMessage(f"Added new editable stroke ({len(raw_points)} dots)")

    def _on_dot_add(self, x: float, y: float) -> None:
        if self._current_result is None or self._current_result.outline_doc is None:
            return
        doc = self._current_result.outline_doc
        updated_doc, changed = doc.insert_point_near(x, y, max_distance=30.0)
        if changed:
            self._push_undo_state(doc)
            self._apply_updated_outlines(updated_doc, affected_paths=None)
            self.statusBar().showMessage("Inserted new control dot on outline")

    def _on_dot_delete(self, x: float, y: float) -> None:
        if self._current_result is None or self._current_result.outline_doc is None:
            return
        doc = self._current_result.outline_doc
        updated_doc, changed = doc.remove_point_near(x, y, max_distance=25.0)
        if changed:
            self._push_undo_state(doc)
            self._apply_updated_outlines(updated_doc, affected_paths=None)
            self.statusBar().showMessage("Deleted control dot")

    def _apply_updated_outlines(self, updated_doc, affected_paths=None) -> None:
        if self._current_result is None or self._layers is None:
            return
        merged_pts = (
            np.vstack([p.point_set.points for p in updated_doc.paths])
            if updated_doc.paths
            else np.empty((0, 2), dtype=np.float64)
        )
        new_ps = PointSet(points=merged_pts, metadata=self._current_result.point_set.metadata)
        self._current_result = PipelineResult(
            point_set=new_ps,
            neighbor_graph=self._current_result.neighbor_graph,
            cluster_result=self._current_result.cluster_result,
            raw_shapes=self._current_result.raw_shapes,
            cleaned_shapes=self._current_result.cleaned_shapes,
            warnings=self._current_result.warnings,
            outline_doc=updated_doc,
        )
        self._canvas.set_editable_points(new_ps.points)
        if affected_paths is not None:
            self._layers.update_outline_paths(affected_paths, updated_doc)
        else:
            self._layers = build_canvas_layers(self._scene, self._current_result)
            self._apply_layer_visibility()

    def _apply_updated_mesh(self, updated_mesh, affected_indices=None) -> None:
        if self._current_result is None or self._layers is None:
            return
        self._current_result = PipelineResult(
            point_set=updated_mesh.point_set,
            neighbor_graph=self._current_result.neighbor_graph,
            cluster_result=self._current_result.cluster_result,
            raw_shapes=self._current_result.raw_shapes,
            cleaned_shapes=self._current_result.cleaned_shapes,
            warnings=self._current_result.warnings,
            point_mesh=updated_mesh,
        )
        self._canvas.set_editable_points(updated_mesh.point_set.points)
        if affected_indices is not None:
            self._layers.update_mesh_vertices(
                affected_indices,
                updated_mesh.point_set.points,
                updated_mesh.triangles,
            )
        else:
            self._layers = build_canvas_layers(self._scene, self._current_result)
            self._apply_layer_visibility()

    def _on_undo_edit(self) -> None:
        if not self._undo_stack or self._current_result is None:
            return
        prev_state = self._undo_stack.pop()
        if self._current_result.outline_doc is not None:
            self._redo_stack.append(self._current_result.outline_doc)
            self._apply_updated_outlines(prev_state, affected_paths=None)
        elif self._current_result.point_mesh is not None:
            self._redo_stack.append(self._current_result.point_mesh)
            self._apply_updated_mesh(prev_state, affected_indices=None)
        self.statusBar().showMessage("Undid last point edit")

    def _on_redo_edit(self) -> None:
        if not self._redo_stack or self._current_result is None:
            return
        next_state = self._redo_stack.pop()
        if self._current_result.outline_doc is not None:
            self._undo_stack.append(self._current_result.outline_doc)
            self._apply_updated_outlines(next_state, affected_paths=None)
        elif self._current_result.point_mesh is not None:
            self._undo_stack.append(self._current_result.point_mesh)
            self._apply_updated_mesh(next_state, affected_indices=None)
        self.statusBar().showMessage("Redid point edit")

    def _on_reset_edits(self) -> None:
        if self._current_result is None:
            return
        if self._original_outline_doc is not None and self._current_result.outline_doc is not None:
            self._undo_stack.clear()
            self._redo_stack.clear()
            self._apply_updated_outlines(self._original_outline_doc, affected_paths=None)
            self.statusBar().showMessage("Reset outlines to original points")
        elif self._original_mesh is not None:
            self._undo_stack.clear()
            self._redo_stack.clear()
            self._apply_updated_mesh(self._original_mesh, affected_indices=None)
            self.statusBar().showMessage("Reset image to original points")

    def _on_pipeline_finished(self, result: PipelineResult) -> None:
        self._current_result = result
        self._original_mesh = result.point_mesh
        self._original_outline_doc = result.outline_doc
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._layers = build_canvas_layers(self._scene, result)
        self._canvas.set_editable_points(result.point_set.points)
        self._apply_layer_visibility()
        self._canvas.fit_contents()

        summary_lines = [
            f"Points: {len(result.point_set)}",
            f"Neighbor Edges: {result.neighbor_graph.edge_count}",
            f"Clusters: {result.cluster_result.cluster_count} "
            f"(Noise: {result.cluster_result.noise_count})",
            f"Shapes: {len(result.cleaned_shapes)}",
        ]
        if result.outline_doc is not None:
            summary_lines.append(f"Outline Paths: {len(result.outline_doc.paths)}")
        if result.point_mesh is not None:
            summary_lines.append(f"Mesh Triangles: {result.point_mesh.triangle_count}")
        if result.warnings:
            summary_lines.append("")
            summary_lines.append("Warnings:")
            summary_lines.extend(f"- {w}" for w in result.warnings[:4])
        self._summary_label.setText("\n".join(summary_lines))
        self._set_busy(False, "Pipeline complete")

    def _on_pipeline_failed(self, error_message: str) -> None:
        self._set_busy(False, "Pipeline failed")
        QMessageBox.warning(self, "Pipeline Error", error_message)

    def _apply_layer_visibility(self) -> None:
        if self._layers is None:
            return
        self._layers.set_visibility(
            show_points=self._show_points_cb.isChecked(),
            show_edges=self._show_edges_cb.isChecked(),
            show_clusters=self._show_clusters_cb.isChecked(),
            show_boundaries=self._show_boundaries_cb.isChecked(),
            show_mesh=self._show_mesh_cb.isChecked(),
        )
