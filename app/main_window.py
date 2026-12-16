"""Main desktop window for PointArt Engine (PySide6).

All geometry algorithms live in ``engine/`` and run on a background worker thread
so the UI remains responsive.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal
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
from engine.export import export_point_mesh_to_svg, export_shapes_to_svg
from engine.pipeline import (
    PipelineConfig,
    PipelineResult,
    process_point_set,
    run_image_mesh_pipeline,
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
        self._layers: CanvasLayers | None = None

        self._scene = QGraphicsScene(self)
        self._canvas = CanvasView(self._scene, self)
        self._canvas.point_dragged.connect(self._on_point_dragged)

        self._build_ui()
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
        self._drag_edit_cb = QCheckBox("Drag Points to Edit")
        self._drag_edit_cb.setChecked(False)
        self._drag_edit_cb.toggled.connect(self._canvas.set_edit_mode)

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
        layout.addWidget(self._drag_edit_cb)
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
        has_mesh = self._current_result.point_mesh is not None
        has_shapes = bool(self._current_result.cleaned_shapes)
        if not has_mesh and not has_shapes:
            QMessageBox.information(
                self,
                "Export SVG",
                "No valid shapes or point mesh available to export yet.",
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
        if self._current_result.point_mesh is not None:
            export_point_mesh_to_svg(self._current_result.point_mesh, file_path)
        else:
            export_shapes_to_svg(
                {"shapes": self._current_result.cleaned_shapes},
                file_path,
            )
        self.statusBar().showMessage(f"Exported SVG to {file_path}")

    def _on_point_dragged(self, vertex_idx: int, new_x: float, new_y: float) -> None:
        if self._current_result is None or self._layers is None:
            return
        mesh = self._current_result.point_mesh
        if mesh is None:
            return
        updated_mesh = mesh.move_point(vertex_idx, new_x, new_y)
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
        self._layers.update_mesh_vertex(
            vertex_idx,
            new_x,
            new_y,
            updated_mesh.point_set.points,
            updated_mesh.triangles,
        )

    def _on_pipeline_finished(self, result: PipelineResult) -> None:
        self._current_result = result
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
