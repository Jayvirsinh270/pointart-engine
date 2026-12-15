# AI Coding Assistant Guide

Use this document as project-specific instructions when asking an AI
coding assistant to work on PointArt Engine.

## 1. Project purpose

PointArt Engine is a desktop-first Python project for procedural 2D
geometry and illustration construction. It processes point sets and
rough sketches into structured, editable shapes. Future directions
include ML-assisted object understanding and optional 3D conversion.

## 2. Product and technology decisions

-   Build a desktop application first.
-   Use Python as the primary language.
-   Use PySide6 for the desktop UI when the UI milestone begins.
-   Use NumPy, SciPy, scikit-learn, OpenCV and Shapely for the geometry
    pipeline.
-   Use PyTorch only when a defined ML task is ready.
-   Keep the core engine independent of the GUI.
-   Prefer SVG for editable 2D export.
-   Do not implement 3D in the initial milestones.

## 3. Working rules

1.  Read `README.md`, `PROJECT_OVERVIEW.md`, `TECHNICAL_ARCHITECTURE.md` , `DEVELOPMENT_ROADMAP.md` and  `CLEAN_CODE_RULES.md` before making structural changes.
2.  Inspect the existing code before editing it.
3.  Work on the current milestone only unless explicitly asked to expand
    scope.
4.  Do not rewrite working modules without a clear reason.
5.  Do not add dependencies unless the task needs them.
6.  Keep functions focused and use descriptive names.
7.  Add type hints and docstrings for public functions.
8.  Validate inputs and return clear errors.
9.  Preserve original point data; do not destructively overwrite source
    data.
10. Add or update tests for algorithm changes.
11. Provide a small runnable example or visualization for new geometry
    functionality.
12. Update `work_log.md` with files changed, decisions, tests and
    remaining issues.

## 4. Geometry and point-data rules

-   Use NumPy arrays for bulk coordinate calculations.
-   Use a consistent 2D coordinate convention and document it.
-   Avoid mixing image coordinates (origin commonly at top-left, Y
    downward) with Cartesian coordinates (Y upward) without an explicit
    conversion.
-   Use stable point IDs when relationships must persist across stages.
-   Distinguish candidate connections from confirmed shape boundaries.
-   Never assume nearest points necessarily belong to the same semantic
    part.
-   Keep algorithm parameters configurable rather than hardcoding them
    throughout the code.
-   Make random generation reproducible through an optional seed.
-   Validate polygons and handle disconnected components explicitly.

## 5. ML rules

-   Do not add an ML model just to make the project appear AI-powered.
-   State the exact prediction task before selecting a model.
-   Prefer evaluating a pretrained model before training a new one.
-   Keep inference behind a small interface so models can be replaced.
-   The geometry engine must still run when no ML model is installed.
-   Measure quality, runtime and memory use on the target machine.
-   Do not introduce reinforcement learning in early milestones.

## 6. GUI rules

-   Keep UI code separate from algorithms.
-   Do not put geometry algorithms directly inside button callbacks.
-   Run expensive work without freezing the interface.
-   Make intermediate stages inspectable: points, clusters, edges,
    boundaries and final shapes.
-   Provide clear parameter controls and reset/undo-friendly operations
    as the UI matures.

## 7. Expected response before coding

Before making a substantial change, briefly state: - Which milestone and
requirement it addresses. - Which files will be created or changed. -
Which libraries are needed and why. - How the result will be tested.

Then implement the smallest complete change.

## 8. Completion report

After coding, report: - What was implemented. - Files changed. -
Commands to run. - Tests performed and their results. - Known
limitations. - Suggested next task.

Do not claim tests passed unless they were actually run.
