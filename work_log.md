# PointArt Engine — Work Log

## 2026-12-13 — Phase 0: Project Setup

### Completed
- Created Python 3.15.0 virtual environment in `.venv/`.
- Installed Phase 0/1 dependencies (`numpy==2.5.5`, `matplotlib==3.11.2`, `pytest==9.2.0`) and recorded them in `requirements.txt`.
- Created initial package structure:
  - `engine/` (`__init__.py`)
  - `engine/data/` (`__init__.py`)
  - `engine/generation/` (`__init__.py`)
  - `tests/` (`__init__.py`, `test_smoke.py`)
- Added `.gitignore` for virtual environments, caches, and generated artifacts.

### Architectural Decisions
- Kept `engine/` completely independent of GUI frameworks (`PySide6` deferred to Phase 7).
- Installed only Phase 0/1 dependencies; deferred `scipy`, `scikit-learn`, `opencv-python`, `shapely`, `svgwrite`, `PySide6`, and `torch` until their respective roadmap phases.
- Deferred `examples/` creation until Phase 1 visualization task to avoid empty placeholder directories.

### Tests
- `.\.venv\Scripts\python.exe -m pytest -v` — verified smoke test (`tests/test_smoke.py`).

### Next
- Task 2 (Phase 1a): Implement `PointSet` data model (`engine/data/point_set.py`) with validation and save/load support.

---

## 2026-12-13 — Phase 1a: PointSet Data Model

### Completed
- Implemented immutable `PointSet` dataclass in `engine/data/point_set.py` (exported via `engine/data/__init__.py`):
  - Validates `(N, 2)` `float64` finite coordinate arrays and marks internal arrays read-only.
  - Validates or auto-generates unique `int64` `point_ids`.
  - Tracks `coordinate_system` (default `cartesian_2d`, +Y upward), per-point `attributes`, and `metadata`.
  - Added `bounds`, `is_empty`, `to_dict`/`from_dict`, and `save_json`/`load_json`.
- Added unit tests in `tests/test_point_set.py` covering defaults, empty/single-point sets, immutability, invalid shapes/NaN/Inf/IDs/attributes, and JSON round-trips.

### Tests
- `.\.venv\Scripts\python.exe -m pytest -v` — **9 passed** (8 `PointSet` tests + 1 smoke test).

### Next
- Task 3 (Phase 1b): Implement configurable uniform random and Poisson-disk point sampling in `engine/generation/sampling.py`.

---

## 2026-12-13 — Phase 1b: Point Generation & Sampling

### Completed
- Implemented `generate_uniform_points` and `generate_poisson_disk_points` (Bridson's algorithm) in `engine/generation/sampling.py` (exported via `engine/generation/__init__.py`).
- Added input validation for `count`, `min_distance`, `max_points`, `k_candidates`, and `bounds`.
- Recorded generation parameters and optional random `seed` in `PointSet.metadata`.
- Added unit tests in `tests/test_sampling.py` verifying counts, bounds, seed determinism, minimum pairwise separation, and invalid inputs.

### Tests
- `.\.venv\Scripts\python.exe -m pytest -v` — **14 passed** (5 sampling tests + 8 `PointSet` tests + 1 smoke test).

### Next
- Task 4 (Phase 1c): Add Matplotlib 2D visualization helper and runnable 1,000-point example (`examples/plot_1000_points.py`).

---

## 2026-12-13 — Phase 1c: 2D Visualization & 1,000-Point Demo

### Completed
- Implemented `plot_point_set` in `engine/visualization/point_plot.py` (exported via `engine/visualization/__init__.py`) for Matplotlib 2D scatter plotting with equal aspect ratio, optional bounding box, and PNG export.
- Added runnable CLI example `examples/plot_1000_points.py` supporting configurable `--method` (`uniform` / `poisson`), `--count`, `--min-distance`, `--seed`, `--save-json`, `--save-plot`, and `--no-show`.
- Added headless unit tests in `tests/test_visualization.py` covering 1,000-point rendering, PNG export, empty `PointSet`, and input validation.

### Tests
- `.\.venv\Scripts\python.exe -m pytest -v` — **17 passed** (3 visualization + 5 sampling + 8 `PointSet` + 1 smoke test).
- Verified `examples/plot_1000_points.py --no-show` for both `uniform` and `poisson` modes.

### Phase 1 Status
- **Phase 1 Complete**: 1,000 points can be generated (structured grid, uniform, or Poisson-disk), saved/loaded as JSON, and visualized in 2D with configurable parameters.
- Added `generate_grid_points` in `engine/generation/sampling.py` and set `examples/plot_1000_points.py` to default to `grid` (e.g., 25 × 40 = 1,000 structured points) with tests in `tests/test_sampling.py` (**19 passed**).
- Fine-tuned Phase 1 canvas: updated `plot_point_set` with widescreen `figsize=(12.0, 6.75)` and `clean=True` mode (hiding axis ticks/spines), and set `examples/plot_1000_points.py` default bounds to `16:9` `(0, 0, 16, 9)` (**20 passed**).
- Increased `examples/plot_1000_points.py` default `--count` to `3600` (`45 × 80` exact `16:9` grid) with `--point-size 8.0` for finer dot-art resolution.

### Next
- Phase 2 (Spatial relationships): Add `scipy` to `requirements.txt` and implement `cKDTree` K-nearest-neighbor and radius-neighbor queries + connection visualization.

---

## 2026-12-13 — Phase 2: Spatial Relationships

### Completed
- Installed `scipy==1.18.1` in `.venv` and recorded it in `requirements.txt`.
- Implemented `NeighborGraph`, `find_k_nearest_neighbors`, and `find_radius_neighbors` using `scipy.spatial.cKDTree` in `engine/spatial/neighbors.py` (exported via `engine/spatial/__init__.py`).
  - Explicitly removes self-connections and deduplicates reciprocal pairs into canonical `(i, j)` edges with `i < j`.
- Extended `plot_point_set` in `engine/visualization/point_plot.py` to overlay `NeighborGraph` edges via `LineCollection` with a `show_connections` toggle.
- Added runnable demo `examples/plot_neighbors.py` supporting `knn` and `radius` queries plus `--hide-connections`.
- Added unit tests in `tests/test_neighbors.py` and `tests/test_visualization.py`.

### Tests
- `.\.venv\Scripts\python.exe -m pytest -v` — **26 passed in 8.03s** (5 neighbor tests + 4 visualization tests + 7 sampling tests + 8 `PointSet` tests + 1 smoke test + 1 connection toggle test).
- Verified `examples/plot_neighbors.py --no-show` for both `knn` (840 unique edges) and `radius` (759 unique edges).

### Next
- Phase 3 (Clustering): Add `scikit-learn` to `requirements.txt` and implement DBSCAN clustering + cluster/noise visualization.

---

## 2026-12-13 — Phase 3: Clustering

### Completed
- Installed `scikit-learn==1.10.0` in `.venv` and recorded it in `requirements.txt`.
- Implemented `ClusterResult`, `NOISE_LABEL`, and `cluster_points_dbscan` in `engine/spatial/clustering.py` (exported via `engine/spatial/__init__.py`).
  - Identifies noise (`-1`) without deleting or mutating original points; provides `to_labeled_point_set()` for non-destructive derived output.
- Added `plot_clusters` in `engine/visualization/point_plot.py` (exported via `engine/visualization/__init__.py`) to display colored clusters and `x`-marked noise points.
- Added runnable demo `examples/plot_clusters.py` with configurable `--eps` and `--min-samples`.
- Added unit tests in `tests/test_clustering.py` and `tests/test_visualization.py`.

### Tests
- `.\.venv\Scripts\python.exe -m pytest -v` — **31 passed in 11.61s**.
- Verified `examples/plot_clusters.py --no-show`:
  - `eps=0.65, min_samples=5` → `395` points, `3` clusters, `30` noise points.
  - `eps=0.35, min_samples=5` → `395` points, `3` clusters, `46` noise points.

### Next
- Phase 4 (Shape boundaries): Add `opencv-python` and/or `shapely`, extract contours/alpha-shapes for simple test shapes, validate polygons, and display boundaries over points.

---

## 2026-12-13 — Phase 4: Shape Boundaries

### Completed
- Installed `shapely==2.2.0` and `opencv-python==5.1.0.95` in `.venv` and updated `requirements.txt`.
- Implemented immutable `Shape` data model in `engine/data/shape.py` (exported via `engine/data/__init__.py`) with Shapely validity checks, `area`, `bounds`, and separate `style` and parent/child hierarchy fields.
- Implemented boundary extraction in `engine/geometry/boundaries.py` (exported via `engine/geometry/__init__.py`):
  - `extract_concave_hull_boundary` and `extract_cluster_boundaries` using `shapely.concave_hull`.
  - `extract_mask_contours` using `cv2.findContours` (`RETR_CCOMP` for outer + hole rings) with explicit Y-down-to-Y-up coordinate conversion (`flip_y=True`).
  - `BoundaryResult` reports degenerate, invalid, or disconnected components clearly via `warnings`.
- Added `plot_boundaries` in `engine/visualization/point_plot.py` and runnable demo `examples/plot_boundaries.py` (`--mode points` and `--mode mask`).
- Added unit tests in `tests/test_shape.py`, `tests/test_boundaries.py`, and `tests/test_visualization.py`.

### Tests
- `.\.venv\Scripts\python.exe -m pytest -v` — **39 passed in 5.10s**.
- Verified `examples/plot_boundaries.py --mode points --no-show` (`632` points, `2` clusters, `2` shapes) and `--mode mask --no-show` (`2` contours + disconnected-contours warning).

### Next
- Phase 5 (Geometry cleanup & SVG): Simplify and smooth boundaries, export editable SVG with layers/separate shapes, and test by reopening the SVG.

---

## 2026-12-13 — Phase 5: Geometry Cleanup & SVG Export

### Completed
- Implemented `simplify_shape` (Ramer-Douglas-Peucker via Shapely) and `smooth_shape_chaikin` (closed-ring Chaikin subdivision with validity repair/checks) in `engine/geometry/smoothing.py` (exported via `engine/geometry/__init__.py`).
- Implemented layered SVG export `export_shapes_to_svg` in `engine/export/svg_exporter.py` (exported via `engine/export/__init__.py`) using standard-library `xml.etree.ElementTree` (no extra dependency needed):
  - Preserves `<g>` layers and separate `<path>` elements with `fill-rule="evenodd"` for holes.
  - Explicitly converts `cartesian_2d` (+Y upward) to SVG (+Y downward) inside a positive `viewBox`.
- Added runnable demo `examples/export_svg_demo.py` demonstrating extraction -> simplify -> smooth -> SVG export -> XML reopen verification.
- Added unit tests in `tests/test_smoothing.py` and `tests/test_svg_exporter.py`.

### Tests
- `.\.venv\Scripts\python.exe -m pytest -v` — **44 passed in 4.06s**.
- Verified `examples/export_svg_demo.py` (`raw=27 -> simplified=12 -> smoothed=48`, reopened SVG with `layers=['reference_raw', 'cleaned_shapes']`).

### Next
- Phase 6 (Sketch input): Add `Pillow`, load a sketch image, normalize size/color, extract foreground masks and contours, and convert contours into `PointSet`s.

---

## 2026-12-13 — Phase 6: Sketch Input

### Completed
- Pinned `pillow==13.0.0` in `requirements.txt`.
- Implemented image loading (`load_sketch_image` with EXIF orientation), size/color normalization (`normalize_sketch`), and mask extraction (`extract_foreground_mask` supporting `otsu`, `fixed`, and `canny`) in `engine/image/preprocessing.py`.
- Implemented `SketchExtractionResult` and `sketch_to_contours` in `engine/image/contours.py` (exported via `engine/image/__init__.py`), reusing `extract_mask_contours` and `simplify_shape` to produce `PointSet`s and validated `Shape`s in `cartesian_2d`.
- Added runnable demo `examples/sketch_to_svg_demo.py` and unit tests in `tests/test_image_sketch.py`.

### Tests
- `.\.venv\Scripts\python.exe -m pytest -v` — **48 passed in 5.40s**.
- Verified `examples/sketch_to_svg_demo.py --method otsu --no-show` (`Shapes: 2 | Contour points: 32`) and `--method canny --no-show` (correctly reports self-intersection warnings on thin Canny edges).

### Next
- Phase 7 (Desktop interface): Add `PySide6` and build the main window, interactive canvas, layer visibility controls, and parameter panels.

---

## 2026-12-13 — Phase 7: Desktop Interface (PySide6)

### Completed
- Installed Python 3.13.17 alongside Python 3.15 (since `shiboken6` has no Python 3.15 wheel yet), recreated `.venv` on Python 3.13.17, and installed `PySide6==6.12.1` + all engine dependencies (`requirements.txt`).
- Created GUI-independent pipeline orchestrator `engine/pipeline/processor.py` (`PipelineConfig`, `PipelineResult`, `process_point_set`, `run_point_pipeline`, `run_sketch_pipeline`).
- Built PySide6 desktop app (`app/main.py`, `app/main_window.py`, `app/canvas/canvas_view.py`, `app/canvas/canvas_items.py`):
  - Zoomable/pannable `CanvasView` (`QGraphicsView`) with `OddEvenFill` polygon hole rendering and Y-up to Y-down conversion.
  - Separate toggleable visual layers: Points, Neighbor Edges, Clusters & Noise, Shape Boundaries.
  - Import Sketch Image, Load/Save PointSet JSON, Export SVG, and configurable pipeline parameter controls.
  - Background execution via `QThreadPool` + `QRunnable` so UI stays responsive.
- Added `tests/test_pipeline.py` and `tests/test_app_smoke.py` (offscreen Qt smoke tests + engine-independence check).

### Tests
- `.\.venv\Scripts\python.exe -m pytest -v` — **54 passed in 16.68s** (Python 3.13.17 + PySide6 6.12.1).
- Updated startup defaults to `grid` (`1000` structured points) with only the `Points` layer visible initially (`Neighbor Edges`, `Clusters`, and `Shape Boundaries` off until toggled).
- Added procedural object-part builder `engine/procedural/builder.py` (`house`, `bird`, `tree`, `car`, `boat`, `star`, `fish`, plus multi-object prompts like `"house and tree"`) and `run_prompt_pipeline` in `engine/pipeline/processor.py`.
- Added **"What do you want to make?"** prompt box to `app/main_window.py` and per-shape style rendering (`fill`, `fill_opacity`, `stroke`) in `app/canvas/canvas_items.py`.
- Added `tests/test_procedural_builder.py` and prompt UI smoke check in `tests/test_app_smoke.py` (**63 passed**).
- Snapped procedural shape vertices and boundary edges directly onto the nearest actual grid dots (`_snap_polygon_to_points` in `engine/procedural/builder.py`), reduced dot radius in `app/canvas/canvas_items.py`, and increased default grid density to `3600` (`45 × 80`) for finer detail.

### Next
- Phase 8 (ML-assisted understanding) or interactive manual point/shape editing tools in the desktop canvas.

---

## 2026-12-15 — Phase 8: ML-Assisted Understanding & Evaluation

### Completed
- Created optional intelligence package `ai/`:
  - `ai/model_manager.py`: Lazy availability checks (`check_torch_availability`) without importing heavy ML packages upfront.
  - `ai/segmentation.py`: Replaceable `SegmentationBackend` protocol with `OtsuBaselineSegmenter`, `AdaptiveSketchSegmenter` (for unevenly lit sketches), lazy-loaded `TorchDeepLabSegmenter` (PyTorch/torchvision DeepLabV3-MobileNetV3), and `segment_to_shapes` bridge to `engine.geometry.extract_mask_contours`.
  - `ai/evaluation.py`: Labeled evaluation dataset (`clean_shapes`, `uneven_lighting`) and benchmark measuring mean IoU, latency (ms), and peak memory (MB).
- Added runnable benchmark `examples/eval_segmentation.py` and unit tests `tests/test_ai_segmentation.py`.
- Application and geometry engine remain 100% usable without `torch`/`torchvision` installed.

### Tests & Benchmark
- `.\.venv\Scripts\python.exe -m pytest -v` — **68 passed in 8.93s**.
- `.\.venv\Scripts\python.exe examples\eval_segmentation.py`:
  - `otsu_baseline`: `mean_IoU=0.706`, `latency=7.32 ms`, `peak_mem=0.29 MB`
  - `adaptive_illumination`: `mean_IoU=0.985`, `latency=137.43 ms`, `peak_mem=1.03 MB`

### Next
- Phase 9 (Object-part structure): Formalize parent/child part hierarchy and independent part selection/editing/export (expanding on `engine/procedural/builder.py` and `Shape` hierarchy).

---

## 2026-12-15 — Phase 9: Object-Part Structure

### Completed
- Implemented immutable `Scene` data model in `engine/data/scene.py` (exported via `engine/data/__init__.py`) with parent/child hierarchy queries (`get_children`, `get_descendants`), non-destructive part selection/restyling/translation (`select_part`, `update_part_style`, `translate_part`), and independent part/scene SVG export (`export_part_svg`, `export_scene_svg`).
- Added `"human"` procedural template (`torso`, `head`, `arm_left`, `arm_right`, `leg_left`, `leg_right`) and wired parent/child part links on `"bird"` and `"human"` in `engine/procedural/builder.py`, plus `build_scene_from_prompt`.
- Added runnable demo `examples/object_parts_demo.py` and unit tests in `tests/test_scene_hierarchy.py`.

### Tests
- `.\.venv\Scripts\python.exe -m pytest -v` — **72 passed in 3.22s**.
- Verified `examples/object_parts_demo.py` (`bird` and `human` hierarchy traversal, part editing, and independent part SVG export).

### Next
- Add root `README.md` + `LICENSE` (with Google Form commercial-inquiry link) for GitHub, or begin Phase 10 (3D extrusion research).

---

## 2026-12-15 — Phase 10: 3D Extrusion Research

### Completed
- Implemented 2D-to-3D extrusion and mesh validation in `engine/geometry/extrusion_3d.py` (exported via `engine/geometry/__init__.py`):
  - `TriangleMesh` with `(V, 3)` finite vertices, `(F, 3)` bounded face indices, `is_watertight_manifold()` topology verification, and Wavefront `.obj` export (`save_obj`).
  - `extrude_shape_to_mesh(shape, depth, z_offset)` using Shapely `constrained_delaunay_triangles` for front/back caps and welded side walls (supporting concave polygons and holes).
- Added runnable Matplotlib 3D preview demo `examples/extrude_3d_demo.py` with authored per-part depths (`house`, `bird`, etc.).
- Added unit tests in `tests/test_extrusion_3d.py`.

### Tests
- `.\.venv\Scripts\python.exe -m pytest -v` — **75 passed in 3.25s**.
- Verified `examples/extrude_3d_demo.py --prompt house --no-show` and `--prompt bird --no-show` (all extruded part meshes reported `watertight=True`).

### Next
- Add root `README.md` + `LICENSE` (with Google Form commercial-inquiry link) and push Phases 9–10 to GitHub.

---

## 2026-12-15 — Detail-Aware Image-to-PointMesh Reconstruction (Step 1)

### Completed
- Implemented `PointMesh`, `sample_detail_points_from_image`, and `image_to_point_mesh` in `engine/geometry/triangulation.py` (exported via `engine/geometry/__init__.py`):
  - Multi-scale Sobel gradient detail probability map + uniform coverage + border anchors so complex images get dense points along edges/features while covering 100% of the image.
  - `scipy.spatial.Delaunay` triangulation with multi-point triangle RGB color sampling and non-destructive `move_point(index, x, y)` support for interactive deformation.
- Added `export_point_mesh_to_svg` in `engine/export/svg_exporter.py` (exported via `engine/export/__init__.py`).
- Added runnable demo `examples/image_to_point_mesh_demo.py` and unit tests `tests/test_triangulation.py`.

### Tests
- `.\.venv\Scripts\python.exe -m pytest -v` — **80 passed in 3.65s**.
- Verified `examples/image_to_point_mesh_demo.py --no-show` (`image=(640, 360) | points=3500 | triangles=6954`).

### Next
- Step 2: Wire "Import 2D Image -> PointMesh" and interactive drag-to-move point deformation into the PySide6 desktop app (`app/`).

---

## 2026-12-15 — Step 2: Edge-Aligned PointMesh + Desktop Integration & Draggable Points

### Completed
- Upgraded `sample_detail_points_from_image` in `engine/geometry/triangulation.py` to extract Canny contour vertices (`_extract_edge_anchor_points`) so bold outlines (trees, branches, path lines) stay sharp in the Delaunay mesh.
- Added `run_image_mesh_pipeline` in `engine/pipeline/processor.py` (with `point_mesh` field on `PipelineResult`).
- Integrated `PointMesh` rendering, **"Import 2D Image (Point Mesh)..."**, **"Point Mesh (Color)"** layer toggle, **"Drag Points to Edit"** interactive vertex dragging, and `PointMesh` SVG export into `app/canvas/canvas_items.py`, `app/canvas/canvas_view.py`, and `app/main_window.py`.
- Added `tests/test_pipeline.py` and `tests/test_app_smoke.py` (**84 passed in 19.57s**).
- Added pretrained `SubjectPriorityDetector` (`ai/importance.py`: OpenCV Haar face/eye cascades + CIELAB color saliency + optional PyTorch DeepLab boost), wired `importance_map` into `engine/geometry/triangulation.py` and `use_subject_priority` into `engine/pipeline/processor.py` + `app/main_window.py`, with tests in `tests/test_ai_importance.py` (**87 passed in 5.21s**).
- Added proportional warp, Undo, and Reset tests (**88 passed in 8.60s**).
- Step 1 (Vector Outline Dots): Implemented `OutlinePath`, `OutlineDocument`, and `image_to_outlines` in `engine/geometry/outlines.py`, plus `export_outlines_to_svg` in `engine/export/svg_exporter.py`, `examples/image_to_outlines_demo.py`, and `tests/test_outlines.py` (**92 passed in 7.88s**).
- Step 2 (High-Detail Outlines + Desktop Integration):
  - Upgraded `image_to_outlines` (`max_dimension=1024`, `num_regions=16`, `detail_tolerance=1.2`, `dot_spacing=10.0`) with adaptive dark-line + Canny extraction for fine hair strands, eyes, and small details.
  - Added `run_outline_pipeline` in `engine/pipeline/processor.py` and wired **`Import 2D Image (Vector Outlines)...`**, outline dot-warping, Undo/Reset, and `export_outlines_to_svg` into `app/` (**94 passed in 4.91s**).
- Fix 1 & Fix 2 (Detail + Easy Editing):
  - Upgraded `image_to_outlines` (`num_regions=24`, DoG + multi-channel LAB Canny fine lines, `max_dimension=1200`, `detail_tolerance=0.75`, `dot_spacing=8.0`).
  - Added path-locked outline editing (`target_path_index` in `OutlineDocument.warp_points`), **Edit Tool** selector (`Pan / View`, `Move Outline Dots`, `Draw New Hair / Detail`), right-click pan while editing, and `add_path` stroke drawing with Undo.
- CPU & UI Performance Optimization:
  - Replaced full-resolution 3-attempt `cv2.kmeans` with 256px proxy K-Means + chunked vectorized assignment, capped OpenCV threads to 2 during quantization, and tuned defaults (`max_dimension=900`, `num_regions=20`, `dot_spacing=10.0`).
  - Enabled `MinimalViewportUpdate` and `DontAdjustForAntialiasing` on `CanvasView`.
- Combination A (Smooth Point-Color Shading + Bezier Vector Outlines):
  - Added `rasterize_smooth_point_mesh` (Gouraud barycentric interpolation via `LinearNDInterpolator`) in `engine/geometry/triangulation.py`.
  - Added `catmull_rom_to_bezier` in `engine/geometry/outlines.py` and smooth `cubicTo` rendering in `app/canvas/canvas_items.py`.
  - Added `run_combined_pipeline` in `engine/pipeline/processor.py` and **`Import 2D Image (Smooth + Bezier Outlines)...`** in `app/main_window.py` (**97 passed in 13.90s**).
- PointMesh & Priority CPU Optimization:
  - Updated `SubjectPriorityDetector.predict` in `ai/importance.py` to run saliency and Haar cascades on a `320px` proxy with `cv2.setNumThreads(2)`.
  - Batched `edges_group` into a single `QGraphicsPathItem` and skipped duplicate cluster dots for `PointMesh` in `app/canvas/canvas_items.py`.
- Added root `README.md` for GitHub covering product value, features, Python 3.13 setup, architecture, tests, and non-commercial licensing with a Google Form placeholder.
- Upgraded editing ergonomics & efficiency:
  - Added `insert_point` / `remove_point` (`OutlinePath`) and `insert_point_near` / `remove_point_near` (`OutlineDocument`) in `engine/geometry/outlines.py`.
  - Added hover dot highlight ring, `Ctrl + Mouse Wheel` live brush-radius resizing, `4: Add / Delete Dot` tool, **Redo (`Ctrl+Y` / `Ctrl+Shift+Z`)**, and `1`–`4` tool shortcuts in `app/canvas/canvas_view.py` and `app/main_window.py`.
- Upgraded `engine/geometry/triangulation.py` for higher portrait/complex-image precision:
  - Switched Sobel detail map and Canny edge extraction from grayscale to 3-channel **CIELAB** ($L^*, a^*, b^*$) so isoluminant color boundaries (lips, skin, eyes, clothing) are preserved.
  - Added 7-point barycentric RGB + variance sampling and **variance-guided adaptive Delaunay refinement** (`refinement_passes=2`), inserting extra vertices inside high-error triangles.
