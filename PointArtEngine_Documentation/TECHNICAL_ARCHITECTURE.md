# Technical Architecture

## 1. Architecture overview

Use a layered architecture:

-   Desktop application layer: user interface, canvas, controls and
    project files.
-   Core engine layer: point data, geometry operations and processing
    pipeline.
-   Optional intelligence layer: image segmentation, classification and
    part recognition.
-   Export layer: SVG and, later, 3D formats.

The core engine must not import PySide6 or depend on GUI objects. The UI
calls the engine and displays its results.

## 2. Recommended technology

  -----------------------------------------------------------------------
  Area                    Library                 Responsibility
  ----------------------- ----------------------- -----------------------
  Main language           Python                  Application and engine

  Desktop UI              PySide6                 Windows, controls and
                                                  interactive canvas

  Arrays and math         NumPy                   Coordinate arrays and
                                                  vector operations

  Spatial algorithms      SciPy                   KDTree, distances and
                                                  Delaunay tools

  Clustering              scikit-learn            DBSCAN and other
                                                  clustering methods

  Image processing        OpenCV                  Thresholding, edges,
                                                  contours and masks

  Geometry operations     Shapely                 2D polygons,
                                                  intersections and
                                                  boundaries

  Image I/O               Pillow                  Load, save and basic
                                                  image operations

  Debug plots             Matplotlib              Inspect intermediate
                                                  algorithm output

  Vector export           SVG / svgwrite          Editable 2D vector
                                                  output

  ML training/inference   PyTorch                 Future segmentation or
                                                  recognition models

  ML deployment           ONNX Runtime            Optional optimized
                                                  model inference

  Future 3D               Open3D, Trimesh,        Point clouds, meshes
                          Blender Python API      and 3D workflows
  -----------------------------------------------------------------------

Do not install or integrate every dependency at the beginning. Add
libraries when a milestone requires them.

## 3. Suggested source structure

``` text
PointArtEngine/
├── app/
│   ├── main.py
│   ├── main_window.py
│   └── canvas/
│       ├── canvas_view.py
│       └── canvas_items.py
├── engine/
│   ├── data/
│   │   ├── point_set.py
│   │   ├── shape.py
│   │   └── scene.py
│   ├── generation/
│   │   └── sampling.py
│   ├── spatial/
│   │   ├── neighbors.py
│   │   └── clustering.py
│   ├── geometry/
│   │   ├── boundaries.py
│   │   ├── triangulation.py
│   │   └── smoothing.py
│   ├── image/
│   │   ├── preprocessing.py
│   │   └── contours.py
│   ├── pipeline/
│   │   └── processor.py
│   └── export/
│       └── svg_exporter.py
├── ai/
│   ├── model_manager.py
│   └── segmentation.py
├── tests/
├── examples/
├── docs/
├── requirements.txt
└── work_log.md
```

This is a target structure. Create modules only when they are needed;
avoid empty files and premature abstractions.

## 4. Core data model

Use explicit data structures rather than passing unrelated lists between
modules.

### PointSet

A point set should contain: - `points`: an N x 2 NumPy array of
floating-point coordinates. - Optional stable point IDs. - Optional
per-point attributes such as source, confidence, label or region ID. -
Coordinate-system metadata.

### Shape

A shape should contain: - Geometry, such as a polygon or path. -
Optional boundary points. - Shape type. - Parent/child relationships. -
Style attributes kept separate from geometry.

### Scene

A scene should contain: - Original input. - Derived point sets. - Shapes
and layers. - Processing settings. - Metadata needed to reproduce the
result.

Preserve original data. Each processing stage should return a new result
or a clearly identified derived object.

## 5. Algorithm choices

### Point generation

-   Uniform random sampling for basic experiments.
-   Poisson Disk Sampling for evenly spaced points with a minimum
    separation.
-   Image/contour sampling for points extracted from sketches.

### Spatial relationships

-   SciPy `cKDTree` for efficient neighbor queries.
-   K-nearest-neighbor or radius-neighbor graphs for candidate
    relationships.

### Clustering

-   DBSCAN for density-based grouping and noise detection.
-   Do not treat proximity clusters as semantic object parts without
    additional evidence.

### Boundary and geometry construction

-   OpenCV contours for raster masks.
-   Alpha shapes or concave-hull methods for point-set boundary
    estimation.
-   Delaunay triangulation for triangulation, with constraints to
    prevent invalid connections across unrelated regions.
-   Shapely for polygon operations and validation.

### Cleanup

-   Ramer-Douglas-Peucker simplification.
-   Chaikin smoothing where appropriate.
-   Bézier paths for editable smooth curves.
-   Validate geometry after each operation.

No single algorithm solves every shape. The pipeline should choose
methods based on the input type and desired output.

## 6. ML integration strategy

ML is optional and should be introduced after a deterministic baseline
exists.

Potential future tasks: - Foreground/background segmentation. - Object
category classification. - Object-part segmentation. - Landmark or
keypoint prediction.

Start by evaluating an existing pretrained segmentation model or a small
U-Net-style model. Measure CPU memory, inference time and output quality
on the target laptop before committing to a model.

ML should provide predictions or masks. The geometry engine should
convert those results into editable geometry.

Reinforcement learning is not part of the initial architecture. Consider
it only if a later optimization task can be expressed with a reliable
reward function and a clear evaluation benchmark.

## 7. Processing pipeline contract

Each stage should: - Accept documented input data. - Validate dimensions
and coordinate ranges. - Return a result plus useful metadata. - Avoid
modifying original inputs. - Raise clear errors for invalid data. - Be
independently testable. - Support deterministic random seeds where
applicable.

## 8. Future 3D direction

A 2D shape does not uniquely determine a 3D object. Depth must be
inferred, authored, or supplied through additional information.

Future 3D work may add: - Depth maps or per-point Z values. - Extrusion
of closed 2D regions. - Front/back surfaces and side walls. - Mesh
validation and topology checks. - Separate object parts and layers.

Do not promise automatic realistic 3D reconstruction from an arbitrary
flat drawing.
