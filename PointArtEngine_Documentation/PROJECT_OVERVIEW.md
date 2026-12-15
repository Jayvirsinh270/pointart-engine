# Project Overview

## 1. Vision

Build a general-purpose procedural 2D shape and illustration engine. It
should help transform point data or rough sketches into structured,
editable geometry.

The system should eventually support many object categories, including
characters, birds, animals, vehicles, buildings, plants and abstract
forms.

The project is not simply a script that connects dots. Its central
challenge is understanding which points and regions belong together and
how they form meaningful geometry.

## 2. Product form

The first product is a **desktop application**.

Why desktop first: - Interactive canvas and visual debugging are central
to development. - Geometry processing and local ML inference can run on
the user's computer. - A desktop interface makes it easier to inspect
intermediate stages. - The core engine can later be exposed through an
API for a web application.

## 3. Input modes

The architecture should eventually support both:

### Mode A: Point-based input

Generate points procedurally or load point data. Points may be random,
evenly distributed, or sampled from a region.

### Mode B: Sketch/image input

Load a rough sketch or reference image. Image-processing and optional ML
components can estimate foreground regions, boundaries and semantic
parts.

These modes may share downstream geometry modules, but they do not have
identical input assumptions.

## 4. Core processing stages

1.  Input and normalization.
2.  Point generation or point extraction.
3.  Spatial indexing and neighborhood analysis.
4.  Clustering and region analysis.
5.  Boundary estimation.
6.  Shape and mesh construction.
7.  Geometry cleanup and simplification.
8.  Object-part organization.
9.  Rendering and export.

## 5. What the first version should do

The first version is a technical prototype, not a complete illustration
editor.

Required: - Generate and display point sets. - Find nearby points
efficiently. - Visualize neighbor connections. - Experiment with
clustering. - Display boundaries for simple test shapes. - Save and
reload test data.

Not required yet: - Automatic generation of polished human characters. -
Automatic interpretation of arbitrary random points. - Custom ML model
training. - Animation or rigging. - 3D conversion. - Cloud services or
user accounts.

## 6. Product principles

-   General-purpose geometry core; specialized object understanding
    where needed.
-   Deterministic and reproducible algorithm results when possible.
-   Editable output rather than a flattened image only.
-   Non-destructive processing: retain original inputs and store derived
    results separately.
-   Human-readable intermediate data and debugging visualizations.
-   Local-first development; no API key or cloud dependency required for
    the initial prototype.

## 7. Important limitation

A collection of points does not contain enough information by itself to
identify a bird, person or vehicle. The system needs additional evidence
or guidance, such as a sketch, silhouette, image mask, labels,
constraints or a trained recognition model. The project should make this
distinction explicit in its design.
