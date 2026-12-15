# PointArt Engine

A desktop-first, Python-based procedural 2D graphics engine that turns
point data and rough sketches into editable shapes and illustrations.
The long-term direction includes optional 3D conversion.

## Current product decision

Build a **desktop application first**, not a website.

-   Desktop UI: PySide6
-   Core engine: independent Python package
-   Initial output: editable 2D geometry and SVG
-   Future output: 3D meshes

## Core workflow

1.  Receive a rough sketch or generate a point distribution.
2.  Analyze point relationships and image regions.
3.  Identify candidate shapes and boundaries.
4.  Construct geometry from selected points.
5.  Simplify and smooth the geometry.
6.  Organize the result into editable object parts and layers.
7.  Render and export the 2D result.

The system must not assume that arbitrary random points automatically
contain a recognizable object. Meaningful reconstruction requires
guidance such as a sketch, silhouette, masks, labels, shape rules, or a
trained model.

## Initial milestone

Create a small, testable prototype that: - Generates 1,000 points. -
Displays them on a canvas. - Finds nearest neighbors. - Visualizes point
connections. - Allows parameters such as point count and neighbor radius
to be changed.

Do not begin with AI training or 3D conversion.

## Documentation

-   `PROJECT_OVERVIEW.md`: goals, scope and product principles.
-   `TECHNICAL_ARCHITECTURE.md`: modules, data flow and technology
    choices.
-   `DEVELOPMENT_ROADMAP.md`: phased implementation plan.
-   `AI_CODING_GUIDE.md`: instructions for AI coding assistants.

## Development principles

-   Keep algorithms independent of the GUI.
-   Prefer small modules with clear inputs and outputs.
-   Preserve original input data; create derived point sets rather than
    destructively editing source data.
-   Make algorithm parameters configurable.
-   Add tests for geometry operations.
-   Visualize intermediate results.
-   Record important decisions and progress in `work_log.md`.
