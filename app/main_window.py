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
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QGraphicsScene,
)

from app.canvas import CanvasLayers, CanvasView, build_canvas_layers
from engine.data import PointSet, Shape
from engine.export import (
    export_fabrication_dxf,
    export_fabrication_svg,
    export_mesh_to_binary_stl,
    export_outlines_to_svg,
    export_point_mesh_to_svg,
    export_shapes_to_svg,
)
from engine.geometry import (
    OutlinePath,
    build_fabrication_3d,
    optimize_score_stroke_order,
    run_preflight_check,
)
from engine.pipeline import (
    PipelineConfig,
    PipelineResult,
    process_point_set,
    run_centerline_pipeline,
    run_combined_pipeline,
    run_image_mesh_pipeline,
    run_outline_pipeline,
    run_photo_cutout_pipeline,
    run_plaque_pipeline,
    run_point_pipeline,
    run_prompt_pipeline,
    run_sketch_pipeline,
)
from engine.procedural import supported_objects
from shapely.geometry import Polygon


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

    def _make_collapsible_section(
        self,
        title: str,
        content_widget: QWidget,
        *,
        expanded: bool = False,
    ) -> tuple[QToolButton, QWidget]:
        """Wrap ``content_widget`` under a simple clickable expand/collapse header."""
        toggle = QToolButton()
        toggle.setText(title)
        toggle.setCheckable(True)
        toggle.setChecked(expanded)
        toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toggle.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )
        toggle.setStyleSheet("QToolButton { border: none; font-weight: bold; padding: 4px 0px; }")
        content_widget.setVisible(expanded)

        def _on_toggle(checked: bool) -> None:
            content_widget.setVisible(checked)
            toggle.setArrowType(
                Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow
            )

        toggle.toggled.connect(_on_toggle)
        return toggle, content_widget

    def _build_ui(self) -> None:
        """Construct the simple 3-step sidebar, canvas viewport, and status bar."""
        central = QWidget(self)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(10)

        controls_container = QWidget()
        controls_layout = QVBoxLayout(controls_container)
        controls_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        controls_layout.setSpacing(10)

        # Primary guided workflow (always visible & beginner-friendly)
        controls_layout.addWidget(self._create_start_group())
        controls_layout.addWidget(self._create_export_group())
        controls_layout.addWidget(self._create_summary_group())
        controls_layout.addWidget(self._create_view_layers_group())

        # Secondary/power-user controls tucked neatly out of the way by default
        self._more_modes_toggle, more_modes_box = self._make_collapsible_section(
            "More Modes (Artistic & Dots)",
            self._create_more_modes_group(),
            expanded=False,
        )
        self._edit_tools_toggle, edit_tools_box = self._make_collapsible_section(
            "Edit & Dot Tools",
            self._create_edit_tools_group(),
            expanded=False,
        )
        self._advanced_toggle, advanced_box = self._make_collapsible_section(
            "Advanced Settings",
            self._create_parameters_group(),
            expanded=False,
        )

        controls_layout.addWidget(self._more_modes_toggle)
        controls_layout.addWidget(more_modes_box)
        controls_layout.addWidget(self._edit_tools_toggle)
        controls_layout.addWidget(edit_tools_box)
        controls_layout.addWidget(self._advanced_toggle)
        controls_layout.addWidget(advanced_box)
        controls_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(340)
        scroll.setWidget(controls_container)

        root_layout.addWidget(scroll)
        root_layout.addWidget(self._canvas, stretch=1)
        self.setCentralWidget(central)

        self.statusBar().showMessage(
            "Start: click '1. Photo Cutout' or '2. B&W Logo / Sketch' on the left."
        )

    def _create_start_group(self) -> QGroupBox:
        """Create the simple primary image-import step."""
        group = QGroupBox("Step 1 — Open Image or Sketch")
        layout = QVBoxLayout(group)

        self._import_cutout_btn = QPushButton("1. Photo Cutout (Laser / Sticker)...")
        self._import_cutout_btn.setStyleSheet(
            "QPushButton { background-color: #1f6feb; color: white; font-weight: bold; "
            "padding: 8px; border-radius: 5px; }"
            "QPushButton:hover { background-color: #1a5fcc; }"
            "QPushButton:disabled { background-color: #7d8590; }"
        )
        self._import_cutout_btn.clicked.connect(self._on_import_photo_cutout)

        self._include_engrave_cb = QCheckBox("Include dark details (Engrave layer)")
        self._include_engrave_cb.setChecked(True)

        self._include_score_cb = QCheckBox("Include fine lines (Score: smile, fingers)")
        self._include_score_cb.setChecked(True)

        self._smart_cutout_cb = QCheckBox("Smart AI Cutout (best for anime & photos)")
        self._smart_cutout_cb.setChecked(True)

        self._cutout_model_combo = QComboBox()
        self._cutout_model_combo.addItem("General Photo (IS-Net)", "isnet-general-use")
        self._cutout_model_combo.addItem("Anime / Illustration (IS-Net Anime)", "isnet-anime")
        self._cutout_model_combo.addItem("Classic Photo (U2-Net)", "u2net")

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("AI Model:"))
        model_row.addWidget(self._cutout_model_combo)

        self._import_sketch_btn = QPushButton("2. B&W Logo / Sketch...")
        self._import_sketch_btn.setStyleSheet("QPushButton { padding: 7px; font-weight: bold; }")
        self._import_sketch_btn.clicked.connect(self._on_import_sketch)

        self._import_centerline_btn = QPushButton("3. Single-Line Sketch (Plotter / Score)...")
        self._import_centerline_btn.setStyleSheet("QPushButton { padding: 7px; font-weight: bold; }")
        self._import_centerline_btn.clicked.connect(self._on_import_centerline)

        self._import_plaque_btn = QPushButton("4. Wood Plaque / Halftone (Wallpapers)...")
        self._import_plaque_btn.setStyleSheet("QPushButton { padding: 7px; font-weight: bold; }")
        self._import_plaque_btn.clicked.connect(self._on_import_plaque)

        self._plaque_hole_cb = QCheckBox("Add top hanging hole on plaque")
        self._plaque_hole_cb.setChecked(False)

        self._invert_sketch_cb = QCheckBox("White logo on dark background (Invert)")
        self._invert_sketch_cb.setChecked(False)

        hint = QLabel(
            "Photo Cutout: stickers & characters.\n"
            "Wood Plaque: glowing/full-frame wallpapers (halftone burn)."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #888888; font-size: 11px;")

        layout.addWidget(self._import_cutout_btn)
        layout.addWidget(self._smart_cutout_cb)
        layout.addLayout(model_row)
        layout.addWidget(self._include_engrave_cb)
        layout.addWidget(self._include_score_cb)
        layout.addSpacing(4)
        layout.addWidget(self._import_sketch_btn)
        layout.addWidget(self._import_centerline_btn)
        layout.addWidget(self._import_plaque_btn)
        layout.addWidget(self._plaque_hole_cb)
        layout.addWidget(self._invert_sketch_cb)
        layout.addWidget(hint)
        return group

    def _create_export_group(self) -> QGroupBox:
        """Create the simple Step 2 export section with inline millimeter width."""
        group = QGroupBox("Step 2 — Export Ready File")
        layout = QVBoxLayout(group)

        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Target Width (mm):"))
        self._export_width_mm_spin = QDoubleSpinBox()
        self._export_width_mm_spin.setRange(5.0, 2000.0)
        self._export_width_mm_spin.setSingleStep(10.0)
        self._export_width_mm_spin.setValue(100.0)
        self._export_width_mm_spin.setSuffix(" mm")
        size_row.addWidget(self._export_width_mm_spin)
        layout.addLayout(size_row)

        margin_row = QHBoxLayout()
        margin_row.addWidget(QLabel("Cut Margin (Sticker):"))
        self._cut_margin_slider = QSlider(Qt.Orientation.Horizontal)
        self._cut_margin_slider.setRange(0, 40)  # 0.0 to 20.0 mm in 0.5 mm steps
        self._cut_margin_slider.setValue(0)
        self._cut_margin_spin = QDoubleSpinBox()
        self._cut_margin_spin.setRange(0.0, 20.0)
        self._cut_margin_spin.setSingleStep(0.5)
        self._cut_margin_spin.setValue(0.0)
        self._cut_margin_spin.setSuffix(" mm")
        self._cut_margin_slider.valueChanged.connect(
            lambda v: self._cut_margin_spin.setValue(v * 0.5)
        )
        self._cut_margin_spin.valueChanged.connect(
            lambda v: self._cut_margin_slider.setValue(int(round(v * 2.0)))
        )
        margin_row.addWidget(self._cut_margin_slider)
        margin_row.addWidget(self._cut_margin_spin)
        layout.addLayout(margin_row)

        self._calibration_square_cb = QCheckBox("Add 10 mm scale-check square")
        self._calibration_square_cb.setChecked(True)
        layout.addWidget(self._calibration_square_cb)

        self._export_fab_svg_btn = QPushButton("Export Fabrication SVG (mm)...")
        self._export_fab_svg_btn.setStyleSheet(
            "QPushButton { background-color: #238636; color: white; font-weight: bold; "
            "padding: 8px; border-radius: 5px; }"
            "QPushButton:hover { background-color: #2ea043; }"
            "QPushButton:disabled { background-color: #7d8590; }"
        )
        self._export_fab_svg_btn.clicked.connect(self._on_export_fabrication_svg)
        layout.addWidget(self._export_fab_svg_btn)

        self._export_dxf_btn = QPushButton("Export DXF (mm — CNC / Laser)...")
        self._export_dxf_btn.clicked.connect(self._on_export_fabrication_dxf)
        layout.addWidget(self._export_dxf_btn)

        self._export_stl_btn = QPushButton("Export 3D STL (mm — 3D Print)...")
        self._export_stl_btn.clicked.connect(self._on_export_3d_stl)
        layout.addWidget(self._export_stl_btn)

        self._preflight_btn = QPushButton("Run Preflight Check")
        self._preflight_btn.clicked.connect(self._on_run_preflight)
        layout.addWidget(self._preflight_btn)

        self._export_svg_btn = QPushButton("Export Basic SVG...")
        self._export_svg_btn.clicked.connect(self._on_export_svg)
        layout.addWidget(self._export_svg_btn)
        return group

    def _create_view_layers_group(self) -> QGroupBox:
        """Create clean visibility toggles and Fit View shortcut."""
        group = QGroupBox("Display Layers")
        layout = QVBoxLayout(group)

        self._preview_mode_combo = QComboBox()
        self._preview_mode_combo.addItem("Cutout Photo (Checkerboard)", "cutout")
        self._preview_mode_combo.addItem("Laser Preview (White Sheet)", "laser")
        self._preview_mode_combo.currentIndexChanged.connect(self._on_preview_mode_changed)

        preview_row = QHBoxLayout()
        preview_row.addWidget(QLabel("Preview:"))
        preview_row.addWidget(self._preview_mode_combo)
        layout.addLayout(preview_row)

        self._show_mesh_cb = QCheckBox("Preview / Color Layer")
        self._show_mesh_cb.setChecked(True)
        self._show_boundaries_cb = QCheckBox("Shape Boundaries (Cut / Engrave)")
        self._show_boundaries_cb.setChecked(False)
        self._show_points_cb = QCheckBox("Points")
        self._show_points_cb.setChecked(True)
        self._show_edges_cb = QCheckBox("Neighbor Edges")
        self._show_edges_cb.setChecked(False)
        self._show_clusters_cb = QCheckBox("Clusters & Noise")
        self._show_clusters_cb.setChecked(False)

        for cb in (
            self._show_mesh_cb,
            self._show_boundaries_cb,
            self._show_points_cb,
            self._show_edges_cb,
            self._show_clusters_cb,
        ):
            cb.toggled.connect(self._apply_layer_visibility)
            layout.addWidget(cb)

        self._fit_view_btn = QPushButton("Fit Canvas to View")
        self._fit_view_btn.clicked.connect(self._canvas.fit_contents)
        layout.addWidget(self._fit_view_btn)
        return group

    def _create_more_modes_group(self) -> QGroupBox:
        """Secondary artistic/procedural modes & JSON I/O."""
        group = QGroupBox("Artistic & Dot Modes")
        layout = QVBoxLayout(group)

        self._prompt_input = QLineEdit()
        self._prompt_input.setPlaceholderText("e.g. house, bird, tree, car")
        self._prompt_input.returnPressed.connect(self._on_build_from_prompt)
        self._build_prompt_btn = QPushButton("Build Picture from Dots")
        self._build_prompt_btn.clicked.connect(self._on_build_from_prompt)

        hint = QLabel("Templates: " + ", ".join(supported_objects()))
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #777777; font-size: 11px;")

        self._import_combined_btn = QPushButton("Import Smooth + Bezier Outlines...")
        self._import_combined_btn.clicked.connect(self._on_import_combined)
        self._import_outlines_btn = QPushButton("Import Vector Outlines...")
        self._import_outlines_btn.clicked.connect(self._on_import_outlines)
        self._import_mesh_btn = QPushButton("Import Low-Poly Point Mesh...")
        self._import_mesh_btn.clicked.connect(self._on_import_image_mesh)
        self._run_btn = QPushButton("Generate Dot Grid & Run")
        self._run_btn.clicked.connect(self._run_generated_points_pipeline)
        self._load_points_btn = QPushButton("Load PointSet JSON...")
        self._load_points_btn.clicked.connect(self._on_load_points)
        self._save_points_btn = QPushButton("Save PointSet JSON...")
        self._save_points_btn.clicked.connect(self._on_save_points)

        layout.addWidget(self._prompt_input)
        layout.addWidget(self._build_prompt_btn)
        layout.addWidget(hint)
        for btn in (
            self._import_combined_btn,
            self._import_outlines_btn,
            self._import_mesh_btn,
            self._run_btn,
            self._load_points_btn,
            self._save_points_btn,
        ):
            layout.addWidget(btn)
        return group

    def _create_edit_tools_group(self) -> QGroupBox:
        """Interactive dot-editing tools (for Vector Outlines & Point Mesh modes)."""
        group = QGroupBox("Edit Controls")
        layout = QVBoxLayout(group)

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
            dark_foreground=not self._invert_sketch_cb.isChecked(),
            include_engrave_details=self._include_engrave_cb.isChecked(),
            include_score_lines=self._include_score_cb.isChecked(),
            use_smart_cutout=self._smart_cutout_cb.isChecked(),
            cutout_model=str(self._cutout_model_combo.currentData()),
            use_subject_priority=self._subject_priority_cb.isChecked(),
        )

    def _set_busy(self, busy: bool, message: str) -> None:
        """Disable action triggers while background processing is running."""
        for btn in (
            self._import_cutout_btn,
            self._build_prompt_btn,
            self._run_btn,
            self._import_combined_btn,
            self._import_outlines_btn,
            self._import_mesh_btn,
            self._import_sketch_btn,
            self._import_centerline_btn,
            self._import_plaque_btn,
            self._load_points_btn,
            self._save_points_btn,
            self._export_svg_btn,
            self._export_fab_svg_btn,
            self._export_dxf_btn,
            self._export_stl_btn,
            self._preflight_btn,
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

    def _on_preview_mode_changed(self) -> None:
        if self._current_result is None:
            return
        mode = str(self._preview_mode_combo.currentData() or "cutout")
        self._layers = build_canvas_layers(self._scene, self._current_result, preview_mode=mode)
        self._apply_layer_visibility()

    def _on_import_photo_cutout(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Photo or Image to Cut Out",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp);;All Files (*)",
        )
        if not file_path:
            return
        self._show_mesh_cb.setChecked(True)
        # In Laser Preview, the white sheet already draws crisp CUT/ENGRAVE lines.
        mode = str(self._preview_mode_combo.currentData() or "cutout")
        self._show_boundaries_cb.setChecked(mode != "laser")
        self._show_points_cb.setChecked(False)
        self._show_edges_cb.setChecked(False)
        self._show_clusters_cb.setChecked(False)
        self._tool_combo.setCurrentIndex(0)
        config = self._read_config()
        model_label = config.cutout_model if config.use_smart_cutout else "GrabCut"
        self._start_worker(
            lambda: run_photo_cutout_pipeline(Path(file_path), config),
            f"Cutting out subject ({model_label}) from {Path(file_path).name}...",
        )

    def _on_import_plaque(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Full-Frame Photo / Wallpaper as Wood Plaque",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp);;All Files (*)",
        )
        if not file_path:
            return
        laser_idx = self._preview_mode_combo.findData("laser")
        if laser_idx >= 0:
            self._preview_mode_combo.setCurrentIndex(laser_idx)
        self._cut_margin_spin.setValue(0.0)
        self._show_mesh_cb.setChecked(True)
        self._show_boundaries_cb.setChecked(False)
        self._show_points_cb.setChecked(False)
        self._show_edges_cb.setChecked(False)
        self._show_clusters_cb.setChecked(False)
        self._tool_combo.setCurrentIndex(0)
        config = self._read_config()
        hanging = self._plaque_hole_cb.isChecked()
        self._start_worker(
            lambda: run_plaque_pipeline(Path(file_path), config, hanging_hole=hanging),
            f"Generating halftone Wood Plaque from {Path(file_path).name}...",
        )

    def _on_import_centerline(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Sketch for Single-Line Centerline Tracing",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp);;All Files (*)",
        )
        if not file_path:
            return
        self._show_boundaries_cb.setChecked(True)
        self._show_points_cb.setChecked(False)
        self._show_edges_cb.setChecked(False)
        self._show_clusters_cb.setChecked(False)
        self._show_mesh_cb.setChecked(False)
        self._tool_combo.setCurrentIndex(0)
        config = self._read_config()
        self._start_worker(
            lambda: run_centerline_pipeline(Path(file_path), config),
            f"Tracing single-line centerlines from {Path(file_path).name}...",
        )

    def _on_import_sketch(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import B&W Logo or Sketch",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp);;All Files (*)",
        )
        if not file_path:
            return
        self._show_boundaries_cb.setChecked(True)
        self._show_points_cb.setChecked(False)
        self._show_edges_cb.setChecked(False)
        self._show_clusters_cb.setChecked(False)
        self._show_mesh_cb.setChecked(False)
        self._tool_combo.setCurrentIndex(0)
        config = self._read_config()
        self._start_worker(
            lambda: run_sketch_pipeline(Path(file_path), config),
            f"Extracting cut outlines from {Path(file_path).name}...",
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

    def _collect_fabrication_payload(self) -> tuple[dict[str, list[Shape]], list]:
        """Collect normalized fabrication layers and SCORE strokes from current result."""
        if self._current_result is None:
            return {}, []
        layers: dict[str, list[Shape]] = {}
        if self._current_result.cutout_layers:
            layers = dict(self._current_result.cutout_layers)
        elif self._current_result.cleaned_shapes:
            layers = {"CUT": self._current_result.cleaned_shapes}
        elif self._current_result.outline_doc is not None:
            cut_shapes: list[Shape] = []
            for path in self._current_result.outline_doc.paths:
                if path.closed and len(path.point_set) >= 3:
                    poly = Polygon(path.point_set.points)
                    if not poly.is_valid:
                        poly = poly.buffer(0)
                    if isinstance(poly, Polygon) and not poly.is_empty and poly.area > 1.0:
                        cut_shapes.append(Shape(geometry=poly, shape_id=path.path_id))
            if cut_shapes:
                layers = {"CUT": cut_shapes}
        return layers, list(self._current_result.score_strokes)

    def _on_run_preflight(self) -> None:
        layers, score_strokes = self._collect_fabrication_payload()
        all_shapes = [s for group in layers.values() for s in group]
        if not all_shapes and not score_strokes:
            QMessageBox.information(
                self,
                "Preflight Check",
                "Open an image or sketch in Step 1 first.",
            )
            return
        report = run_preflight_check(
            shapes=all_shapes,
            strokes=score_strokes,
            target_width_mm=float(self._export_width_mm_spin.value()),
        )
        lines = [report.summary_line()]
        if score_strokes:
            opt = optimize_score_stroke_order(score_strokes)
            lines.append(
                f"Plotter/Score travel reduced by {opt.reduction_pct:.1f}% "
                f"({opt.raw_travel:.0f} -> {opt.optimized_travel:.0f} px)."
            )
        for issue in report.issues:
            lines.append(f"- [{issue.severity.upper()}] {issue.message}")
        QMessageBox.information(self, "Fabrication Preflight Check", "\n".join(lines))
        self.statusBar().showMessage(report.summary_line())

    def _on_export_3d_stl(self) -> None:
        layers, _ = self._collect_fabrication_payload()
        cut_shapes = layers.get("CUT", [])
        if not cut_shapes:
            QMessageBox.information(
                self,
                "Export 3D STL",
                "Open a photo cutout, B&W logo/sketch, or wood plaque first.",
            )
            return
        preset_labels = [
            "Keychain / Embossed Sign (with keyring hole)",
            "Cookie Cutter (1.2 mm blade + flange)",
            "Flat Extrusion (solid silhouette)",
        ]
        preset_keys = ("keychain_sign", "cookie_cutter", "flat_extrusion")
        choice, ok = QInputDialog.getItem(
            self,
            "3D Print Preset",
            "Choose what to generate:",
            preset_labels,
            0,
            False,
        )
        if not ok:
            return
        preset = preset_keys[preset_labels.index(choice)]
        target_width_mm = float(self._export_width_mm_spin.value())
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export 3D Printable Binary STL",
            f"pointart_{preset}.stl",
            "STL Files (*.stl)",
        )
        if not file_path:
            return
        try:
            fab3d = build_fabrication_3d(
                cut_shapes,
                layers.get("ENGRAVE", []),
                preset=preset,
                target_width_mm=target_width_mm,
            )
            export_mesh_to_binary_stl(fab3d.mesh, file_path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "3D STL Export Error", str(exc))
            return
        wt_text = "watertight" if fab3d.all_watertight else "check topology"
        self.statusBar().showMessage(
            f"Exported {target_width_mm:.0f}mm {preset} STL "
            f"({fab3d.mesh.face_count} tris, {wt_text}) to {file_path}"
        )

    def _on_export_fabrication_dxf(self) -> None:
        layers, score_strokes = self._collect_fabrication_payload()
        if not layers and not score_strokes:
            QMessageBox.information(
                self,
                "Export DXF",
                "No cut outlines or score lines available yet. Use Step 1 to open an image.",
            )
            return
        target_width_mm = float(self._export_width_mm_spin.value())
        cut_margin_mm = float(self._cut_margin_spin.value())
        cal_mm = 10.0 if self._calibration_square_cb.isChecked() else None
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Fabrication DXF (mm)",
            "fabrication_cut.dxf",
            "DXF Files (*.dxf)",
        )
        if not file_path:
            return
        export_fabrication_dxf(
            layers,
            file_path,
            target_width_mm=target_width_mm,
            cut_margin_mm=cut_margin_mm,
            score_strokes=score_strokes if score_strokes else None,
            optimize_order=True,
            calibration_square_mm=cal_mm,
        )
        self.statusBar().showMessage(
            f"Exported {target_width_mm:.0f}mm R2010 DXF to {file_path}"
        )

    def _on_export_fabrication_svg(self) -> None:
        layers, score_strokes = self._collect_fabrication_payload()
        if not layers and not score_strokes:
            QMessageBox.information(
                self,
                "Export Fabrication SVG",
                "No cut outlines or score lines available yet. Use Step 1 to open an image.",
            )
            return

        target_width_mm = float(self._export_width_mm_spin.value())
        cut_margin_mm = float(self._cut_margin_spin.value())
        cal_mm = 10.0 if self._calibration_square_cb.isChecked() else None
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Fabrication SVG (mm)",
            "fabrication_cut.svg",
            "SVG Files (*.svg)",
        )
        if not file_path:
            return
        export_fabrication_svg(
            layers,
            file_path,
            target_width_mm=target_width_mm,
            cut_margin_mm=cut_margin_mm,
            score_strokes=score_strokes if score_strokes else None,
            fit_bezier=True,
            optimize_order=True,
            calibration_square_mm=cal_mm,
        )
        parts = [f"{len(v)} {k}" for k, v in layers.items()]
        if score_strokes:
            parts.append(f"{len(score_strokes)} SCORE")
        layer_summary = " + ".join(parts)
        margin_note = f", +{cut_margin_mm:.1f}mm margin" if cut_margin_mm > 0.0 else ""
        self.statusBar().showMessage(
            f"Exported {target_width_mm:.0f}mm SVG ({layer_summary}{margin_note}) to {file_path}"
        )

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
            point_mesh=self._current_result.point_mesh,
            outline_doc=updated_doc,
            smooth_shading_image=self._current_result.smooth_shading_image,
            cutout_layers=self._current_result.cutout_layers,
            cutout_preview_image=self._current_result.cutout_preview_image,
            laser_preview_image=self._current_result.laser_preview_image,
            cutout_backend=self._current_result.cutout_backend,
            score_strokes=self._current_result.score_strokes,
        )
        self._canvas.set_editable_points(new_ps.points)
        if affected_paths is not None:
            self._layers.update_outline_paths(affected_paths, updated_doc)
        else:
            mode = str(self._preview_mode_combo.currentData() or "cutout")
            self._layers = build_canvas_layers(self._scene, self._current_result, preview_mode=mode)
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
            outline_doc=self._current_result.outline_doc,
            smooth_shading_image=self._current_result.smooth_shading_image,
            cutout_layers=self._current_result.cutout_layers,
            cutout_preview_image=self._current_result.cutout_preview_image,
            laser_preview_image=self._current_result.laser_preview_image,
            cutout_backend=self._current_result.cutout_backend,
            score_strokes=self._current_result.score_strokes,
        )
        self._canvas.set_editable_points(updated_mesh.point_set.points)
        if affected_indices is not None:
            self._layers.update_mesh_vertices(
                affected_indices,
                updated_mesh.point_set.points,
                updated_mesh.triangles,
            )
        else:
            mode = str(self._preview_mode_combo.currentData() or "cutout")
            self._layers = build_canvas_layers(self._scene, self._current_result, preview_mode=mode)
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
        mode = str(self._preview_mode_combo.currentData() or "cutout")
        self._layers = build_canvas_layers(self._scene, result, preview_mode=mode)
        self._canvas.set_editable_points(result.point_set.points)
        self._apply_layer_visibility()
        self._canvas.fit_contents()

        summary_lines: list[str] = []
        if result.cutout_backend == "clahe_halftone_plaque":
            dot_n = len(result.cutout_layers.get("ENGRAVE", []))
            score_n = len(result.score_strokes)
            summary_lines.append(
                f"Wood Plaque ready: {dot_n} halftone dots + {score_n} sharp edge lines"
            )
            summary_lines.append(
                f"Target export width: {self._export_width_mm_spin.value():.0f} mm"
            )
        elif result.cutout_layers:
            cut_n = len(result.cutout_layers.get("CUT", []))
            eng_n = len(result.cutout_layers.get("ENGRAVE", []))
            score_n = len(result.score_strokes)
            summary_lines.append(
                f"Ready to export: {cut_n} Cut + {eng_n} Engrave + {score_n} Score line(s)"
            )
            if result.cutout_backend:
                summary_lines.append(f"Backend: {result.cutout_backend}")
            summary_lines.append(
                f"Target export width: {self._export_width_mm_spin.value():.0f} mm"
            )
        elif result.score_strokes:
            summary_lines.append(
                f"Ready to export: {len(result.score_strokes)} single-line Score stroke(s)"
            )
            summary_lines.append(
                f"Target export width: {self._export_width_mm_spin.value():.0f} mm"
            )
        summary_lines.extend(
            [
                f"Points: {len(result.point_set)}",
                f"Neighbor Edges: {result.neighbor_graph.edge_count}",
                f"Clusters: {result.cluster_result.cluster_count} "
                f"(Noise: {result.cluster_result.noise_count})",
                f"Shapes: {len(result.cleaned_shapes)}",
            ]
        )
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
