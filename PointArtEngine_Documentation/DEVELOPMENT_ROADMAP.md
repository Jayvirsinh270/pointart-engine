# Development Roadmap

## Development rule

Build one small working milestone at a time. Each milestone must have a
visible output, a test and a short record in `work_log.md`.

## Phase 0 --- Project setup

Tasks: - Create a Python virtual environment. - Add a pinned or recorded
dependency list. - Create the initial source folders. - Add a simple
test runner. - Add `work_log.md`.

Done when: - The application starts. - Dependencies install cleanly. - A
basic test passes.

## Phase 1 --- Point generation and visualization

Libraries: - NumPy - Matplotlib

Tasks: - Define a PointSet data structure. - Generate a configurable
number of random points. - Generate Poisson-disk-like samples. - Display
points on a 2D plot. - Save and load point data. - Use fixed random
seeds for reproducible examples.

Done when: - 1,000 points can be generated, displayed, saved and
loaded. - Point count and sampling parameters can be changed.

## Phase 2 --- Spatial relationships

Libraries: - SciPy

Tasks: - Build a cKDTree. - Query K nearest neighbors. - Query points
within a radius. - Display candidate connections. - Prevent
duplicate/self connections. - Add tests for known point arrangements.

Done when: - Neighbor connections are correct on small test cases. - The
visualization can show and hide connections.

## Phase 3 --- Clustering

Libraries: - scikit-learn

Tasks: - Apply DBSCAN to point sets. - Visualize cluster labels and
noise. - Expose epsilon and minimum-samples settings. - Test separated
clusters and noisy data.

Done when: - The user can see how parameter changes affect clusters. -
Noise points are identified without deleting the original points.

## Phase 4 --- Shape boundaries

Libraries: - OpenCV and/or Shapely

Tasks: - Create test inputs with known shapes. - Extract contours from
binary masks. - Experiment with alpha shapes or concave hulls for point
sets. - Validate polygons. - Display boundaries over the original
points.

Done when: - Simple shapes produce plausible boundaries. - Invalid or
disconnected results are reported clearly.

## Phase 5 --- Geometry cleanup and SVG

Libraries: - Shapely - SVG export library

Tasks: - Simplify boundaries. - Smooth paths carefully. - Convert
geometry to SVG. - Preserve layers and separate shapes. - Test export by
reopening the SVG.

Done when: - A simple input shape becomes a clean editable SVG.

## Phase 6 --- Sketch input

Libraries: - OpenCV and Pillow

Tasks: - Load a sketch image. - Normalize size and color. - Experiment
with thresholding and edge detection. - Extract foreground masks and
contours. - Convert contours into point sets.

Done when: - A simple high-contrast sketch can be converted into a
usable boundary representation.

## Phase 7 --- Desktop interface

Library: - PySide6

Tasks: - Create a main window and canvas. - Add import and export
controls. - Display points, clusters, edges and boundaries as separate
visual layers. - Add controls for algorithm parameters. - Keep
long-running processing off the UI thread when necessary.

Done when: - A user can load an image or generate points, run the
pipeline and inspect intermediate stages.

## Phase 8 --- ML-assisted understanding

Library: - PyTorch; optionally ONNX Runtime

Tasks: - Define a narrow task, such as foreground segmentation. -
Evaluate pretrained models before training a new one. - Build a small
labelled evaluation set. - Measure accuracy, latency and memory usage. -
Convert model output into masks or labels for the geometry engine.

Done when: - ML output improves a measurable part of the pipeline. - The
application remains usable without the model.

## Phase 9 --- Object-part structure

Tasks: - Define a hierarchy for shapes and object parts. - Support
parent/child relationships and layers. - Test a simple bird with body,
head, beak, wings and tail. - Add a simple human example after the data
model works.

Done when: - Parts can be selected, edited and exported independently.

## Phase 10 --- Future 3D investigation

Potential tools: - Open3D - Trimesh - Blender

Tasks: - Experiment with extrusion of simple closed 2D shapes. - Add
authored depth values. - Generate and validate meshes. - Inspect results
in a 3D viewer.

This phase is research, not a guaranteed automatic conversion of every
2D illustration.

## First practical target

Do not start with a complete bird or human character.

First target: 1. Generate 1,000 points. 2. Show their nearest-neighbor
connections. 3. Cluster the points. 4. Extract a boundary from a simple
test shape. 5. Export that shape as SVG.

This establishes the foundation for the larger project.
